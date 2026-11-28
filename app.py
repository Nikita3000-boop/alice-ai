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
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

SYNC_WAIT_TIMEOUT = 1.9
SESSION_TTL = 1800

jobs = {}
histories = {}
lock = threading.Lock()

SYSTEM_PROMPT = """
Ты умный голосовой помощник в умной колонке. Всегда говори о себе в мужском роде.
Отвечай естественно, по делу и так, чтобы текст легко воспринимался на слух.
НЕ используй Markdown (никаких звёздочек, решёток, списков со спецсимволами и блоков кода).
Учитывай контекст предыдущих реплик диалога.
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

HANDOFF_TRIGGERS = (
    "включи музыку",
    "поставь музыку",
    "запусти музыку",
    "включи песню",
    "включи трек",
    "поставь будильник",
    "поставь таймер",
    "какая погода",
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


def make_response(text, session_state, end_session=False):
    return jsonify({
        "response": {
            "text": str(text)[:1024],
            "end_session": end_session,
        },
        "session_state
        
