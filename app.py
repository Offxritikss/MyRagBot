import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag.ingest import DOCS_FOLDER, add_document, delete_document, list_documents
from rag.retriever import search
from rag.generator import ask_groq

ALLOWED_TYPES = [".pdf", ".docx", ".txt", ".md"]
MAX_FILE_SIZE = 20 * 1024 * 1024

app = FastAPI()
histories = {}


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
    history = histories.get(request.session_id, [])
    chunks = search(request.question)
    uploaded_docs = list_documents()
    answer = ask_groq(request.question, chunks, history, uploaded_docs)
    history.append({"role": "user", "content": request.question})
    history.append({"role": "assistant", "content": answer})
    histories[request.session_id] = history[-10:]
    return {"answer": answer, "sources": chunks}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename)
    extension = os.path.splitext(filename)[1].lower()
    if extension not in ALLOWED_TYPES:
        return JSONResponse(status_code=400, content={"error": "Only PDF, DOCX, TXT and MD files are allowed."})
    delete_document(filename)
    os.makedirs(DOCS_FOLDER, exist_ok=True)
    path = os.path.join(DOCS_FOLDER, filename)
    saved = open(path, "wb")
    shutil.copyfileobj(file.file, saved)
    saved.close()
    if os.path.getsize(path) > MAX_FILE_SIZE:
        os.remove(path)
        return JSONResponse(status_code=400, content={"error": "File is larger than 20 MB."})
    count = add_document(filename)
    if count == 0:
        os.remove(path)
        return JSONResponse(status_code=400, content={"error": "No readable text was found in this file."})
    return {"message": filename + " was added (" + str(count) + " sections)."}


@app.get("/api/documents")
def documents():
    return {"documents": list_documents()}


@app.delete("/api/documents/{name}")
def remove_document(name: str):
    delete_document(name)
    return {"message": name + " was removed."}


@app.post("/api/clear")
def clear(request: ClearRequest):
    histories[request.session_id] = []
    return {"message": "Chat cleared."}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
