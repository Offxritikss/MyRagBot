import json
import os
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import onnxruntime as ort
from pypdf import PdfReader
from tokenizers import Tokenizer

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.getenv("DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
RUNTIME_DIR = DATA_DIR if DATA_DIR else BASE_DIR

DOCS_FOLDER = os.path.join(RUNTIME_DIR, "docs")
STORE_FILE = os.path.join(RUNTIME_DIR, "vector_store.json")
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


def _ensure_onnx_files():
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "model.onnx")
    tokenizer_path = os.path.join(MODEL_DIR, "tokenizer.json")

    # Reuse existing local Chroma cache if present so no download is needed locally
    chroma_cache_dir = os.path.expanduser("~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx")
    if not os.path.exists(model_path) and os.path.exists(os.path.join(chroma_cache_dir, "model.onnx")):
        model_path = os.path.join(chroma_cache_dir, "model.onnx")
    if not os.path.exists(tokenizer_path) and os.path.exists(os.path.join(chroma_cache_dir, "tokenizer.json")):
        tokenizer_path = os.path.join(chroma_cache_dir, "tokenizer.json")

    if not os.path.exists(model_path):
        tmp_model = model_path + ".tmp"
        urllib.request.urlretrieve(ONNX_MODEL_URL, tmp_model)
        os.replace(tmp_model, model_path)

    if not os.path.exists(tokenizer_path):
        tmp_tok = tokenizer_path + ".tmp"
        urllib.request.urlretrieve(TOKENIZER_URL, tmp_tok)
        os.replace(tmp_tok, tokenizer_path)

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
    encoded = tokenizer.encode_batch(texts)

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


class LightweightVectorStore:
    """Minimal JSON + NumPy vector store replacing ChromaDB for lightweight serverless deploys."""

    def __init__(self, store_path):
        self.store_path = store_path
        self._records = []
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self._records = data
            except (OSError, json.JSONDecodeError):
                self._records = []
        self._loaded = True

    def _save(self):
        parent = os.path.dirname(self.store_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = self.store_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._records, f)
        os.replace(tmp_path, self.store_path)

    def count(self):
        self._ensure_loaded()
        return len(self._records)

    def add(self, ids, documents, embeddings, metadatas):
        self._ensure_loaded()
        for chunk_id, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            self._records.append({
                "id": chunk_id,
                "document": doc,
                "embedding": emb,
                "metadata": meta,
            })
        self._save()

    def delete(self, where=None):
        self._ensure_loaded()
        if not where:
            return
        source = where.get("source")
        if source is None:
            return
        before = len(self._records)
        self._records = [r for r in self._records if r["metadata"].get("source") != source]
        if len(self._records) != before:
            self._save()

    def get(self, where=None, limit=None, include=None):
        self._ensure_loaded()
        records = self._records
        if where and "source" in where:
            target = where["source"]
            records = [r for r in records if r["metadata"].get("source") == target]
        if limit is not None:
            records = records[:limit]

        return {
            "ids": [r["id"] for r in records],
            "documents": [r["document"] for r in records],
            "metadatas": [r["metadata"] for r in records],
        }

    def query(self, query_embeddings, n_results=5, where=None):
        self._ensure_loaded()
        records = self._records
        if where and "source" in where:
            target = where["source"]
            records = [r for r in records if r["metadata"].get("source") == target]

        if not records:
            empty = [[] for _ in query_embeddings]
            return {"documents": empty, "metadatas": empty, "distances": empty}

        matrix = np.array([r["embedding"] for r in records], dtype=np.float32)
        q_matrix = np.array(query_embeddings, dtype=np.float32)

        # Squared L2 distance matches ChromaDB's default L2 distance space
        diffs = matrix[None, :, :] - q_matrix[:, None, :]
        dists = np.sum(diffs * diffs, axis=2)

        k = min(n_results, len(records))
        out_docs, out_metas, out_dists = [], [], []
        for row_dists in dists:
            top_indices = np.argsort(row_dists)[:k]
            out_docs.append([records[i]["document"] for i in top_indices])
            out_metas.append([records[i]["metadata"] for i in top_indices])
            out_dists.append([float(row_dists[i]) for i in top_indices])

        return {"documents": out_docs, "metadatas": out_metas, "distances": out_dists}


collection = LightweightVectorStore(STORE_FILE)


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
    result = collection.get(include=["metadatas"])
    names = []
    for metadata in result["metadatas"]:
        if metadata["source"] not in names:
            names.append(metadata["source"])
    names.sort()
    return names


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
