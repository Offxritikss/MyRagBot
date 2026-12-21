import os
import shutil
import traceback
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag.ingest import DOCS_FOLDER, add_document, chat_store, delete_document, list_documents
from rag.retriever import search
from rag.generator import (
    answer_greeting_or_meta,
    ask_clarification,
    ask_groq,
    rewrite_previous_answer,
    route_message,
)

ALLOWED_TYPES = [".pdf", ".docx", ".txt", ".md"]
MAX_FILE_SIZE = 20 * 1024 * 1024

app = FastAPI()


class ChatRequest(BaseModel):
    question: str
    session_id: str


class ClearRequest(BaseModel):
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat")
def chat(request: ChatRequest):
    history = chat_store.get_history(request.session_id)
    recent_history = history[-5:]
    uploaded_docs = list_documents()
    decision = route_message(request.question, recent_history)
    route = decision["route"]

    if route == "greeting_or_meta":
        chunks = []
        answer = answer_greeting_or_meta(request.question, recent_history, uploaded_docs)
    elif route == "style_instruction":
        chunks = chat_store.get_last_sources(request.session_id)
        answer = rewrite_previous_answer(request.question, recent_history, chunks)
    elif route == "unclear":
        chunks = []
        answer = ask_clarification(request.question, recent_history)
    elif route == "followup":
        search_query = decision["query"] or request.question
        chunks = search(search_query)
        if chunks:
            answer = ask_groq(search_query, chunks, recent_history, uploaded_docs)
            chat_store.set_last_sources(request.session_id, chunks)
        else:
            answer = ask_clarification(request.question, recent_history)
    else:
        chunks = search(request.question)
        answer = ask_groq(request.question, chunks, recent_history, uploaded_docs)
        chat_store.set_last_sources(request.session_id, chunks)

    chat_store.add_exchange(request.session_id, request.question, answer)
    return {"answer": answer, "sources": chunks}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    extension = os.path.splitext(filename)[1].lower()
    if extension not in ALLOWED_TYPES:
        return JSONResponse(status_code=400, content={"error": "Only PDF, DOCX, TXT and MD files are allowed."})
    path = os.path.join(DOCS_FOLDER, filename)
    try:
        delete_document(filename)
        os.makedirs(DOCS_FOLDER, exist_ok=True)
        with open(path, "wb") as saved:
            shutil.copyfileobj(file.file, saved)
        if os.path.getsize(path) > MAX_FILE_SIZE:
            os.remove(path)
            return JSONResponse(status_code=400, content={"error": "File is larger than 20 MB."})
        count = add_document(filename)
        if count == 0:
            os.remove(path)
            return JSONResponse(status_code=400, content={"error": "No readable text was found in this file."})
        return {"message": filename + " was added (" + str(count) + " sections)."}
    except Exception as exc:
        traceback.print_exc()
        if os.path.exists(path):
            os.remove(path)
        return JSONResponse(status_code=500, content={"error": "Upload failed: " + str(exc)})


@app.get("/api/documents")
def documents():
    return {"documents": list_documents()}


@app.delete("/api/documents/{name}")
def remove_document(name: str):
    delete_document(name)
    return {"message": name + " was removed."}


@app.post("/api/clear")
def clear(request: ClearRequest):
    chat_store.clear(request.session_id)
    return {"message": "Chat cleared."}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
