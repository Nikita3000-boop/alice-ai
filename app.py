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

SYNC_WAIT_TIMEOUT = 1.9
SESSION_TTL = 1800

jobs = {}
histories = {}
lock = threading.Lock()

RADIO_STREAMS = {
    "default": {
        "title": "Лоуфай-радио для фона",
        "url": "https://streams.ilovemusic.de/iloveradio17.mp3",
    },
    "рок": {
        "title": "Рок-радио",
        "url": "https://streams.ilovemusic.de/iloveradio21.mp3",
    },
    "ретро": {
        "title": "Ретро-хиты",
        "url": "https://streams.ilovemusic.de/iloveradio26.mp3",
    },
    "поп": {
        "title": "Поп-музыка",
        "url": "https://streams.ilovemusic.de/iloveradio1.mp3",
    },
}

SYSTEM_PROMPT = """
Ты умный голосовой помощник в умной колонке.
Отвечай естественно, по делу и так, чтобы текст легко воспринимался на слух.
НЕ используй Markdown (никаких звёздочек, решёток, списков со спецсимволами и блоков кода).
Учитывай контекст предыдущих реплик диалога.
Если спрашивают про погоду, новости, курсы валют или актуальные события — используй поиск Google и называй точные данные.
Не задавай встречных вопросов в конце ответа, если в этом нет явной необходимости.
На простые вопросы отвечай в 1-3 предложениях, на сложные — структурированно и понятно.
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

MUSIC_PAUSE_WORDS = {
    "пауза",
    "поставь на паузу",
    "останови музыку",
    "выключи музыку",
    "тишина",
}

MUSIC_PLAY_TRIGGERS = (
    "включи музыку",
    "включи радио",
    "поставь музыку",
    "запусти музыку",
    "включи лоуфай",
    "включи рок",
    "включи ретро",
    "включи поп",
)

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
    text = re.sub(r"```[\s\S]*?```", " [фрагмент кода опущен] ", text)
    text = re.sub(r"[*#_`~>|]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_chunks(text, limit=950):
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
    with lock:
        cleanup_old_sessions()
        entry = histories.get(session_id)
        past = list(entry["messages"]) if entry else []

    contents = past + [{"role": "user", "parts": [{"text": new_question}]}]
    return contents


def save_turn(session_id, question, answer):
    with lock:
        entry = histories.setdefault(
            session_id, {"updated": time.time(), "messages": []}
        )
        entry["updated"] = time.time()
        entry["messages"].extend([
            {"role": "user", "parts": [{"text": question}]},
            {"role": "model", "parts": [{"text": answer}]},
        ])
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
            "tools": [{"google_search": {}}],
            "generationConfig": {
                "maxOutputTokens": 700,
                "temperature": 0.4,
            },
        },
        timeout=35,
    )

    result.raise_for_status()
    body = result.json()
    parts = body["candidates"][0]["content"]["parts"]
    text_parts = [p.get("text", "") for p in parts if "text" in p]
    return " ".join(text_parts).strip()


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


def pick_radio_stream(normalized_text):
    for genre, stream in RADIO_STREAMS.items():
        if genre != "default" and genre in normalized_text:
            return stream
    return RADIO_STREAMS["default"]


def make_response(text, session_state, end_session=False, directives=None):
    resp = {
        "text": str(text)[:1024],
        "end_session": end_session,
    }
    if directives:
        resp["directives"] = directives

    return jsonify({
        "response": resp,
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
    req_type = data.get("request", {}).get("type", "SimpleUtterance")

    if req_type in ("AudioPlayer.PlaybackStarted", "AudioPlayer.PlaybackFinished", "AudioPlayer.PlaybackNearlyFinished", "AudioPlayer.PlaybackStopped"):
        return make_response("", {})

    if req_type == "AudioPlayer.PlaybackFailed":
        return make_response("Не удалось подключиться к радиопотоку. Попробуй другую волну.", {})

    command = data.get("request", {}).get("command", "")
    command = command.strip() if isinstance(command, str) else ""
    normalized = re.sub(r"[^\w\s]", "", command.lower()).strip()

    session_id = get_session_id(data)
    state = data.get("state", {})
    session_state = state.get("session", {})

    if normalized in STOP_EXACT:
        with lock:
            jobs.pop(session_id, None)
            histories.pop(session_id, None)
        return make_response(
            "Хорошо, выключаю режим ИИ. До связи!",
            {},
            end_session=True,
            directives={"audio_player": {"action": "Stop"}},
        )

    if normalized in MUSIC_PAUSE_WORDS:
        return make_response(
            "Ставлю музыку на паузу. Я на связи, можешь задавать вопросы.",
            session_state,
            directives={"audio_player": {"action": "Stop"}},
        )

    if any(trigger in normalized for trigger in MUSIC_PLAY_TRIGGERS):
        stream = pick_radio_stream(normalized)
        directives = {
            "audio_player": {
                "action": "Play",
                "item": {
                    "stream": {
                        "url": stream["url"],
                        "offset_ms": 0,
                        "token": str(uuid.uuid4()),
                    },
                    "metadata": {
                        "title": stream["title"],
                        "sub_title": "Онлайн-поток",
                    },
                },
            }
        }
        return make_response(
            f"Включаю {stream['title']}.",
            session_state,
            directives=directives,
        )

    if data.get("session", {}).get("new") and not command:
        return make_response(
            "Gemini на связи. Могу отвечать на вопросы, смотреть погоду и включать радио.",
            session_state,
        )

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

    return make_response(
        "Вопрос объёмный, нужно ещё пару секунд. Скажи «дальше», чтобы услышать ответ.",
        session_state,
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 10000)),
    )
    
