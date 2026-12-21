import os
import tempfile
import xml.etree.ElementTree as ET
import zipfile

import httpx
import numpy as np
import onnxruntime as ort
from pypdf import PdfReader
from tokenizers import Tokenizer

from rag.database import SQLiteChatStore, SQLiteVectorStore

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.getenv("DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
RUNTIME_DIR = DATA_DIR if DATA_DIR else BASE_DIR

DOCS_FOLDER = os.path.join(RUNTIME_DIR, "docs")
DB_FILE = os.path.join(RUNTIME_DIR, "myragbot.db")
MODEL_DIR = (
    os.path.join(DATA_DIR, "onnx_model")
    if DATA_DIR
    else os.path.expanduser("~/.cache/myragbot/onnx_minilm")
)

ONNX_MODEL_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx"
TOKENIZER_URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json"

_session = None
_tokenizer = None
_input_names = None


def _download_file(url, dest_path):
    tmp_path = dest_path + ".tmp"
    try:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url, headers={"User-Agent": "MyRagBot/1.0"}) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as out:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            out.write(chunk)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _get_writable_model_dir():
    for candidate in (MODEL_DIR, os.path.join(tempfile.gettempdir(), "myragbot_onnx")):
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_test")
            with open(probe, "wb") as f:
                f.write(b"1")
            os.remove(probe)
            return candidate
        except OSError:
            continue
    return MODEL_DIR


def _ensure_onnx_files():
    target_dir = _get_writable_model_dir()
    model_path = os.path.join(target_dir, "model.onnx")
    tokenizer_path = os.path.join(target_dir, "tokenizer.json")

    # Reuse existing local Chroma cache if present so no download is needed locally
    chroma_cache_dir = os.path.expanduser("~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx")
    if not os.path.exists(model_path) and os.path.exists(os.path.join(chroma_cache_dir, "model.onnx")):
        model_path = os.path.join(chroma_cache_dir, "model.onnx")
    if not os.path.exists(tokenizer_path) and os.path.exists(os.path.join(chroma_cache_dir, "tokenizer.json")):
        tokenizer_path = os.path.join(chroma_cache_dir, "tokenizer.json")

    if not os.path.exists(model_path):
        _download_file(ONNX_MODEL_URL, model_path)

    if not os.path.exists(tokenizer_path):
        _download_file(TOKENIZER_URL, tokenizer_path)

    return model_path, tokenizer_path


def get_model():
    """Lazily initialize and return the ONNX Runtime session and tokenizer."""
    global _session, _tokenizer, _input_names
    if _session is None or _tokenizer is None:
        model_path, tokenizer_path = _ensure_onnx_files()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        _session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        _input_names = {inp.name for inp in _session.get_inputs()}
        _tokenizer = Tokenizer.from_file(tokenizer_path)
        _tokenizer.enable_truncation(max_length=256)
        _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    return _session, _tokenizer


def embed_texts(texts):
    """Encode texts into L2-normalized 384-dim embeddings using ONNX Runtime."""
    if not texts:
        return []
    session, tokenizer = get_model()
    if hasattr(tokenizer, "encode_batch"):
        encoded = tokenizer.encode_batch(texts)
    else:
        encoded = [tokenizer.encode(text) for text in texts]

    input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
    attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

    inputs = {}
    if "input_ids" in _input_names:
        inputs["input_ids"] = input_ids
    if "attention_mask" in _input_names:
        inputs["attention_mask"] = attention_mask
    if "token_type_ids" in _input_names:
        inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

    outputs = session.run(None, inputs)
    token_embeddings = outputs[0]

    mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(token_embeddings * mask_expanded, axis=1)
    counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
    mean_pooled = summed / counts

    norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
    normalized = mean_pooled / np.clip(norms, a_min=1e-12, a_max=None)
    return normalized.tolist()


collection = SQLiteVectorStore(DB_FILE)
chat_store = SQLiteChatStore(DB_FILE)


def read_pdf(path):
    pages = []
    reader = PdfReader(path)
    for number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append((number + 1, text))
    return pages


def read_docx(path):
    """Extract paragraphs and tables from a .docx archive using stdlib only."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts = []
    with zipfile.ZipFile(path) as archive:
        if "word/document.xml" not in archive.namelist():
            return [(1, "")]
        xml_bytes = archive.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", ns)
    if body is None:
        return [(1, "")]

    for child in body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            texts = [t.text for t in child.findall(".//w:t", ns) if t.text]
            parts.append("".join(texts))
        elif tag == "tbl":
            for row in child.findall(".//w:tr", ns):
                cells = []
                for cell in row.findall(".//w:tc", ns):
                    cell_paras = []
                    for p in cell.findall(".//w:p", ns):
                        p_texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
                        cell_paras.append("".join(p_texts))
                    cells.append(" ".join(filter(None, cell_paras)))
                parts.append(" | ".join(cells))

    return [(1, "\n".join(parts))]


def read_text_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        text = file.read()
    return [(1, text)]


def read_document(path):
    name = path.lower()
    if name.endswith(".pdf"):
        return read_pdf(path)
    if name.endswith(".docx"):
        return read_docx(path)
    if name.endswith(".txt") or name.endswith(".md"):
        return read_text_file(path)
    return []


def split_into_chunks(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        piece = text[start:end].strip()
        if piece != "":
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def is_indexed(filename):
    result = collection.get(where={"source": filename}, limit=1)
    return len(result["ids"]) > 0


def add_document(filename):
    path = os.path.join(DOCS_FOLDER, filename)
    pages = read_document(path)
    ids = []
    texts = []
    metadatas = []
    count = 0
    for page_number, page_text in pages:
        for chunk in split_into_chunks(page_text):
            ids.append(filename + "_" + str(count))
            texts.append(chunk)
            metadatas.append({"source": filename, "page": page_number})
            count = count + 1
    if len(texts) == 0:
        return 0

    embeddings = embed_texts(texts)
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    return len(texts)


def delete_document(filename):
    collection.delete(where={"source": filename})
    path = os.path.join(DOCS_FOLDER, filename)
    if os.path.exists(path):
        os.remove(path)


def list_documents():
    return collection.list_sources()


def index_all_documents():
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
    for filename in os.listdir(DOCS_FOLDER):
        if filename.startswith("."):
            continue
        if is_indexed(filename):
            print("Skipping " + filename + " (already indexed)")
            continue
        count = add_document(filename)
        print("Indexed " + filename + " - " + str(count) + " chunks")


if __name__ == "__main__":
    index_all_documents()
