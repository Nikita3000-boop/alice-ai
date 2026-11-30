import os
import re
import logging
import threading
import uuid
import time
from datetime import datetime
import requests
from ddgs import DDGS

from flask import Flask, request, jsonify

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
CUSTOM_MODEL = os.getenv("GEMINI_MODEL")

FAST_MODELS = [
    m for m in [
        CUSTOM_MODEL,
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ] if m
]

SYNC_WAIT_TIMEOUT = 3.2
SESSION_TTL = 1800

jobs = {}
histories = {}
lock = threading.Lock()

BASE_SYSTEM_PROMPT = (
    "Ты умный и живой голосовой ИИ-помощник, работающий на базе модели {model_name} от Google. "
    "Никогда не называй себя Алисой или разработкой Яндекса — если спрашивают, кто ты или какая модель используется, честно называй {model_name}. "
    "Всегда говори о себе в мужском роде. "
    "Давай содержательный, понятный ответ средней длины (обычно 4–7 предложений): раскрывай суть вопроса полностью, но без лишней воды и длинных вступлений. "
    "НЕ используй Markdown (никаких звёздочек, решёток, списков со спецсимволами и блоков кода), так как ответ озвучивается голосом. "
    "Учитывай контекст предыдущих реплик диалога. "
    "Если к запросу приложены свежие результаты поиска из интернета — опирайся в первую очередь на них."
)

STOP_EXACT = {
    "стоп", "хватит", "выход", "выйти", "выключи ии",
    "отключи ии", "закончить", "завершить разговор", "выйти из режима",
}

HANDOFF_TRIGGERS = (
    "включи музыку", "поставь музыку", "запусти музыку",
    "включи песню", "включи трек", "поставь будильник",
    "поставь таймер", "какая погода",
)

SEARCH_TRIGGERS = (
    "поищи", "найди в интернете", "загугли", "новости",
    "курс доллара", "курс евро", "сколько стоит", "кто выиграл", "счет матча",
)

CHECK_WORDS = ("что ответил", "готов ли ответ", "покажи ответ", "ответил ли ии")
NEXT_WORDS = {"дальше", "продолжай", "продолжи", "ещё", "еще", "далее"}


def get_system_prompt(model_name):
    today = datetime.now().strftime("%d.%m.%Y")
    prompt = BASE_SYSTEM_PROMPT.format(model_name=model_name)
    return f"Сегодняшняя дата: {today}. {prompt}"


def get_session_id(data):
    return data.get("session", {}).get("session_id") or "default"


def clean_for_tts(text):
    text = re.sub(r"```[\s\S]*?```", " [код опущен] ", text)
    text = re.sub(r"[*#_`~>|]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def split_chunks(text, limit=950):
    if len(text) <= limit:
        return [text]
    chunks = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind(". ", 0, limit)
        if cut == -1:
            cut = remaining.rfind(" ", 0, limit)
        cut = limit if cut == -1 else cut + 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def cleanup_old_sessions():
    now = time.time()
    for sid in [k for k, v in histories.items() if now - v["updated"] > SESSION_TTL]:
        histories.pop(sid, None)
    for sid in [k for k, v in jobs.items() if now - v["created"] > SESSION_TTL]:
        jobs.pop(sid, None)


def search_web(query):
    try:
        results = DDGS().text(query, region="ru-ru", max_results=3)
        if not results:
            return ""
        return "\n".join(f"- {r.get('title', '')}: {r.get('body', '')}" for r in results)
    except Exception:
        logging.warning("Web search failed")
        return ""


def get_history_contents(session_id, new_question):
    with lock:
        cleanup_old_sessions()
        entry = histories.get(session_id)
        past = list(entry["messages"]) if entry else []

    lower_q = new_question.lower()
    user_payload = new_question
    if any(t in lower_q for t in SEARCH_TRIGGERS):
        web_data = search_web(new_question)
        if web_data:
            user_payload = f"{new_question}\n\nСвежие данные из интернета:\n{web_data}"

    return past + [{"role": "user", "parts": [{"text": user_payload}]}]


def save_turn(session_id, question, answer):
    with lock:
        entry = histories.setdefault(session_id, {"updated": time.time(), "messages": []})
        entry["updated"] = time.time()
        entry["messages"].extend([
            {"role": "user", "parts": [{"text": question}]},
            {"role": "model", "parts": [{"text": answer}]},
        ])
        entry["messages"] = entry["messages"][-6:]


def _call_model(model_name, contents):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    gen_config = {
        "maxOutputTokens": 750,
        "temperature": 0.5,
    }
    if "2.5" in model_name:
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    res = requests.post(
        url,
        headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": get_system_prompt(model_name)}]},
            "contents": contents,
            "generationConfig": gen_config,
        },
        timeout=15,
    )
    res.raise_for_status()
    parts = res.json()["candidates"][0]["content"]["parts"]
    return " ".join(p.get("text", "") for p in parts if "text" in p).strip()


def ask_gemini(contents):
    if not API_KEY:
        raise RuntimeError("Не настроен ключ Gemini")
    last_err = None
    for m in FAST_MODELS:
        try:
            return _call_model(m, contents)
        except Exception as err:
            last_err = err
            logging.warning("Model %s failed: %s", m, err)
    raise last_err


def process_question(session_id, job_id, question, contents, done_event):
    try:
        cleaned = clean_for_tts(ask_gemini(contents))
        chunks = split_chunks(cleaned)
        save_turn(session_id, question, cleaned)
        with lock:
            job = jobs.get(session_id)
            if job and job["id"] == job_id:
                job["status"] = "done"
                job["chunks"] = chunks
    except Exception:
        logging.exception("Gemini processing error")
        with lock:
            job = jobs.get(session_id)
            if job and job["id"] == job_id:
                job["status"] = "error"
    finally:
        done_event.set()


def format_chunks_response(session_id, job):
    chunks = job.get("chunks", [])
    if not chunks:
        jobs.pop(session_id, None)
        return "Ответ получился пустым. Попробуй спросить иначе."
    first = chunks.pop(0)
    if chunks:
        job["chunks"] = chunks
        return f"{first} ... Продолжить? Скажи: дальше."
    jobs.pop(session_id, None)
    return first


def make_response(text, session_state, end_session=False):
    return jsonify({
        "response": {"text": str(text)[:1024], "end_session": end_session},
        "session_state": session_state,
        "version": "1.0",
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/", methods=["GET", "POST"])
def alice():
    if request.method == "GET":
        return "Alice AI server is running!"

    data = request.get_json(silent=True) or {}
    command = data.get("request", {}).get("command", "")
    command = command.strip() if isinstance(command, str) else ""
    normalized = re.sub(r"[^\w\s]", "", command.lower()).strip()

    session_id = get_session_id(data)
    session_state = data.get("state", {}).get("session", {})

    if normalized in STOP_EXACT:
        with lock:
            jobs.pop(session_id, None)
            histories.pop(session_id, None)
        return make_response("Хорошо, выключил режим ИИ. До связи!", {}, end_session=True)

    if any(t in normalized for t in HANDOFF_TRIGGERS):
        with lock:
            jobs.pop(session_id, None)
            histories.pop(session_id, None)
        return make_response("Передаю управление Алисе — повтори запрос.", {}, end_session=True)

    if data.get("session", {}).get("new") and not command:
        return make_response("На связи. Задавай любой вопрос.", session_state)

    if normalized in NEXT_WORDS or any(w in normalized for w in CHECK_WORDS):
        with lock:
            job = jobs.get(session_id)
            if not job:
                answer = "Сейчас нет отложенного ответа."
            elif job["status"] == "working":
                answer = "Ещё секунду, додумываю."
            elif job["status"] == "error":
                jobs.pop(session_id, None)
                answer = "Не получилось получить ответ. Спроси ещё раз."
            else:
                answer = format_chunks_response(session_id, job)
        return make_response(answer, session_state)

    if not command:
        return make_response("Слушаю. Какой у тебя вопрос?", session_state)

    if not API_KEY:
        return make_response("Не настроен ключ Gemini на сервере.", session_state)

    with lock:
        current = jobs.get(session_id)
        if current and current["status"] == "working":
            return make_response("Ещё отвечаю на прошлый вопрос, скажи «дальше».", session_state)

        job_id = str(uuid.uuid4())
        done_event = threading.Event()
        jobs[session_id] = {"id": job_id, "status": "working", "chunks": [], "created": time.time()}

    threading.Thread(
        target=lambda: process_question(
            session_id, job_id, command, get_history_contents(session_id, command), done_event
        ),
        daemon=True,
    ).start()

    if done_event.wait(timeout=SYNC_WAIT_TIMEOUT):
        with lock:
            job = jobs.get(session_id)
            if job and job["id"] == job_id:
                if job["status"] == "done":
                    answer = format_chunks_response(session_id, job)
                else:
                    jobs.pop(session_id, None)
                    answer = "Ошибка при обращении к нейросети. Попробуй ещё раз."
            else:
                answer = "Ответ потерялся. Повтори вопрос."
        return make_response(answer, session_state)

    return make_response("Секунду, почти готово — скажи «дальше».", session_state)


@app.route("/ask", methods=["POST"])
def watch_ask():
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify({"answer": "Пустой вопрос."}), 400
    if not API_KEY:
        return jsonify({"answer": "Не задан GEMINI_API_KEY."}), 500

    for model in FAST_MODELS:
        try:
            sys_prompt = (
                f"Ты умный ИИ-помощник на умных часах на базе модели {model} от Google. "
                f"Если спрашивают, какая модель используется — честно называй {model}. "
                "Отвечай содержательно, средней длиной (4–6 предложений), по делу. "
                "НЕ используй Markdown (никаких звёздочек, решёток и блоков кода)."
            )
            payload = {
                "systemInstruction": {"parts": [{"text": sys_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": q}]}],
                "generationConfig": {"temperature": 0.5, "maxOutputTokens": 800},
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            r = requests.post(
                url,
                headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"},
                json=payload,
                timeout=25,
            )
            if r.status_code == 200:
                parts = r.json()["candidates"][0]["content"]["parts"]
                ans = " ".join(p.get("text", "") for p in parts if "text" in p).strip()
                return jsonify({"answer": clean_for_tts(ans)})
        except Exception:
            continue
    return jsonify({"answer": "Ошибка нейросети. Повтори запрос."}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 10000)))
    t_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify({"answer": "Пустой вопрос."}), 400
    if not API_KEY:
        return jsonify({"answer": "Не задан GEMINI_API_KEY."}), 500

    sys_prompt = (
        "Ты краткий ИИ-помощник на умных часах. "
        "Отвечай по делу, максимум 3-5 коротких предложений. "
        "НЕ используй Markdown (никаких звёздочек, решёток и блоков кода)."
    )
    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": q}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 450},
    }
    for model in FAST_MODELS:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            r = requests.post(
                url,
                headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"},
                json=payload,
                timeout=25,
            )
            if r.status_code == 200:
                parts = r.json()["candidates"][0]["content"]["parts"]
                ans = " ".join(p.get("text", "") for p in parts if "text" in p).strip()
                return jsonify({"answer": clean_for_tts(ans)})
        except Exception:
            continue
    return jsonify({"answer": "Ошибка нейросети. Повтори запрос."}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 10000)))
    
