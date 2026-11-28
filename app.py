import os
import re
import logging
import threading
import uuid
import time
import requests

from flask import Flask, request, jsonify

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

# Сколько секунд ждём ответ сразу, прежде чем перевести в фоновый режим
SYNC_WAIT_TIMEOUT = 1.9
# Время жизни сессии в памяти (30 минут)
SESSION_TTL = 1800

jobs = {}
histories = {}  # {session_id: {"updated": timestamp, "messages": [...]}}
lock = threading.Lock()

SYSTEM_PROMPT = """
Ты умный голосовой помощник в умной колонке.
Отвечай естественно, по делу и так, чтобы текст легко воспринимался на слух.
НЕ используй Markdown (никаких звёздочек, решёток, списков со спецсимволами и блоков кода).
Учитывай контекст предыдущих реплик диалога.
Не задавай встречных вопросов в конце ответа, если в этом нет явной необходимости.
На простые вопросы отвечай в 1-3 предложениях, на сложные — структурированно и понятно.
Не выдумывай факты. Если не знаешь — скажи честно.
"""

STOP_EXACT = {
    "стоп",
    "хватит",
    "выход",
    "выйти",
    "выключи ии",
    "отключи ии",
    "закончить",
    "завершить разговор",
    "выйти из режима",
}

CHECK_WORDS = (
    "что ответил",
    "готов ли ответ",
    "покажи ответ",
    "ответил ли ии",
)

NEXT_WORDS = {"дальше", "продолжай", "продолжи", "ещё", "еще", "далее"}


def get_session_id(data):
    session = data.get("session", {})
    return session.get("session_id") or "default"


def clean_for_tts(text):
    """Очищает текст от Markdown и лишних символов перед озвучкой Алисой."""
    text = re.sub(r"```[\s\S]*?```", " [фрагмент кода опущен] ", text)
    text = re.sub(r"[*#_`~>|]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_chunks(text, limit=950):
    """Аккуратно режет длинный текст по границам предложений, чтобы не обрывать на полуслове."""
    if len(text) <= limit:
        return [text]

    chunks = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind(". ", 0, limit)
        if cut == -1:
            cut = remaining.rfind(" ", 0, limit)
        if cut == -1:
            cut = limit
        else:
            cut += 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def cleanup_old_sessions():
    """Удаляет устаревшие диалоги и задачи из памяти."""
    now = time.time()
    expired_hist = [
        sid for sid, item in histories.items()
        if now - item["updated"] > SESSION_TTL
    ]
    for sid in expired_hist:
        histories.pop(sid, None)

    expired_jobs = [
        sid for sid, job in jobs.items()
        if now - job["created"] > SESSION_TTL
    ]
    for sid in expired_jobs:
        jobs.pop(sid, None)


def get_history_contents(session_id, new_question):
    """Формирует массив contents с учётом последних 6 сообщений (3 пары вопрос-ответ)."""
    with lock:
        cleanup_old_sessions()
        entry = histories.get(session_id)
        past = list(entry["messages"]) if entry else []

    contents = past + [{"role": "user", "parts": [{"text": new_question}]}]
    return contents


def save_turn(session_id, question, answer):
    """Сохраняет вопрос и ответ в историю сессии."""
    with lock:
        entry = histories.setdefault(
            session_id, {"updated": time.time(), "messages": []}
        )
        entry["updated"] = time.time()
        entry["messages"].extend([
            {"role": "user", "parts": [{"text": question}]},
            {"role": "model", "parts": [{"text": answer}]},
        ])
        # Храним максимум 6 последних сообщений (3 обмена репликами)
        entry["messages"] = entry["messages"][-6:]


def ask_gemini(contents):
    if not API_KEY:
        raise RuntimeError("Не настроен ключ Gemini")

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL}:generateContent"
    )

    result = requests.post(
        url,
        headers={
            "x-goog-api-key": API_KEY,
            "Content-Type": "application/json",
        },
        json={
            "systemInstruction": {
                "parts": [{"text": SYSTEM_PROMPT}]
            },
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": 700,
                "temperature": 0.4,
            },
        },
        timeout=35,
    )

    result.raise_for_status()
    body = result.json()
    return body["candidates"][0]["content"]["parts"][0]["text"]


def process_question(session_id, job_id, question, contents, done_event):
    try:
        raw_answer = ask_gemini(contents)
        cleaned = clean_for_tts(raw_answer)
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
    """Выдаёт первую часть ответа и оставляет хвост в буфере, если ответ длинный."""
    chunks = job.get("chunks", [])
    if not chunks:
        jobs.pop(session_id, None)
        return "Ответ получился пустым. Попробуй спросить иначе."

    first = chunks.pop(0)
    if chunks:
        job["chunks"] = chunks
        return f"{first} ... Продолжить? Скажи: дальше."
    else:
        jobs.pop(session_id, None)
        return first


def make_response(text, session_state, end_session=False):
    return jsonify({
        "response": {
            "text": str(text)[:1024],
            "end_session": end_session,
        },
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
    state = data.get("state", {})
    session_state = state.get("session", {})

    # 1. Выход из навыка по точному совпадению стоп-команды
    if normalized in STOP_EXACT:
        with lock:
            jobs.pop(session_id, None)
            histories.pop(session_id, None)
        return make_response(
            "Хорошо, выключаю режим ИИ. До связи!",
            {},
            end_session=True,
        )

    # 2. Первый запуск навыка без вопроса
    if data.get("session", {}).get("new") and not command:
        return make_response(
            "Gemini на связи. Задавай любой вопрос.",
            session_state,
        )

    # 3. Проверка готовности фонового ответа ИЛИ чтение следующей части ("дальше")
    if normalized in NEXT_WORDS or any(word in normalized for word in CHECK_WORDS):
        with lock:
            job = jobs.get(session_id)
            if not job:
                answer = "Сейчас нет готового продолжения или отложенного ответа."
            elif job["status"] == "working":
                answer = "Ещё думаю над ответом. Скажи «дальше» через пару секунд."
            elif job["status"] == "error":
                jobs.pop(session_id, None)
                answer = "Не получилось получить ответ от Gemini. Попробуй задать вопрос ещё раз."
            else:
                answer = format_chunks_response(session_id, job)

        return make_response(answer, session_state)

    if not command:
        return make_response(
            "Я слушаю. Какой у тебя вопрос?",
            session_state,
        )

    if not API_KEY:
        return make_response(
            "Не настроен ключ Gemini на сервере.",
            session_state,
        )

    # 4. Проверяем, не висит ли уже активный запрос
    with lock:
        current = jobs.get(session_id)
        if current and current["status"] == "working":
            return make_response(
                "Я ещё обрабатываю предыдущий вопрос. Скажи «дальше», чтобы проверить.",
                session_state,
            )

        job_id = str(uuid.uuid4())
        done_event = threading.Event()
        jobs[session_id] = {
            "id": job_id,
            "status": "working",
            "chunks": [],
            "created": time.time(),
        }

    contents = get_history_contents(session_id, command)

    thread = threading.Thread(
        target=process_question,
        args=(session_id, job_id, command, contents, done_event),
        daemon=True,
    )
    thread.start()

    # 5. Гибридное ожидание: даём модели 2.3 секунды ответить сразу
    finished_in_time = done_event.wait(timeout=SYNC_WAIT_TIMEOUT)

    if finished_in_time:
        with lock:
            job = jobs.get(session_id)
            if job and job["id"] == job_id:
                if job["status"] == "done":
                    answer = format_chunks_response(session_id, job)
                else:
                    jobs.pop(session_id, None)
                    answer = "Ошибка при обращении к Gemini. Попробуй ещё раз."
            else:
                answer = "Ответ потерялся. Повтори вопрос."
        return make_response(answer, session_state)

    # Если за 2.3 секунды не успела — переводим в фоновый режим без падения по таймауту
    return make_response(
        "Вопрос объёмный, нужно ещё пару секунд. Скажи «дальше», чтобы услышать ответ.",
        session_state,
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 10000)),
    )
    
