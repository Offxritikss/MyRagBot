import difflib
import os
import re
from dotenv import load_dotenv
from groq import Groq
from rag.ingest import embed_texts, collection, list_documents

load_dotenv()

NUMBER_OF_RESULTS = 5
MAX_DISTANCE = 1.48
LEXICAL_MAX_DISTANCE = 1.62
MAX_SUMMARY_CHUNKS = 9
REWRITE_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

INTENT_KEYWORDS = {
    "summarize",
    "summarise",
    "summary",
    "explain",
    "explanation",
    "brief",
    "briefly",
    "overview",
    "outline",
    "describe",
    "highlights",
    "keypoints",
    "tldr",
    "recap",
    "digest",
    "gist",
    "rundown",
    "abstract",
    "synopsis",
    "elaborate",
    "clarify",
    "walkthrough",
    "breakdown",
    "takeaways",
    "condense",
    "shorten",
}

GENERIC_FILLER_WORDS = {
    "please", "can", "could", "would", "you", "me", "us", "give", "provide",
    "make", "do", "tell", "show", "write", "a", "an", "the", "this", "these",
    "that", "those", "it", "them", "all", "every", "each", "my", "our", "your",
    "uploaded", "doc", "docs", "document", "documents", "file", "files",
    "pdf", "docx", "txt", "md", "of", "about", "on", "for", "in", "to", "from",
    "what", "is", "are", "was", "were", "be", "with", "key", "points", "main",
    "short", "quick", "full", "complete", "entire", "whole", "content", "contents",
    "into", "words", "note", "notes", "summary",
}

CONVERSATIONAL_OR_META_PATTERNS = (
    r"^(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|bye|goodbye|how are you)\b",
    r"\b(who are you|what are you|what can you do|how do you help|how many|number of|count of|list|which)\b.*\b(doc|docs|document|documents|file|files)?\b",
)


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunk_order_key(chunk_id, metadata):
    page = metadata.get("page", 0)
    match = re.search(r"_(\d+)$", chunk_id)
    idx = int(match.group(1)) if match else 0
    return (page, idx)


def _fuzzy_normalize_token(token, candidates, cutoff=0.8):
    if token in candidates or len(token) < 4:
        return token
    matches = difflib.get_close_matches(token, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else token


def _get_collection_vocabulary():
    res = collection.get(include=["documents"])
    vocab = set()
    for doc_text in res.get("documents", []):
        for word in _tokenize(doc_text):
            if len(word) >= 4:
                vocab.add(word)
    return vocab


def _correct_query_typos(question, doc_names):
    vocab = _get_collection_vocabulary()
    for name in doc_names:
        for word in _tokenize(os.path.splitext(name)[0]):
            if len(word) >= 4:
                vocab.add(word)
    all_candidates = vocab | INTENT_KEYWORDS | GENERIC_FILLER_WORDS

    tokens = _tokenize(question)
    corrected = [_fuzzy_normalize_token(t, all_candidates, cutoff=0.8) for t in tokens]
    return " ".join(corrected)


def _match_mentioned_documents(question, doc_names):
    q_lower = question.lower()
    q_tokens = _tokenize(question)
    matched = []
    for name in doc_names:
        stem = os.path.splitext(name)[0].lower()
        stem_tokens = [t for t in _tokenize(stem) if len(t) > 2]
        if name.lower() in q_lower or (stem and stem in q_lower):
            matched.append(name)
            continue
        if len(stem_tokens) >= 2:
            hits = sum(
                1 for st in stem_tokens
                if st in q_tokens or any(
                    difflib.SequenceMatcher(None, qt, st).ratio() >= 0.78
                    for qt in q_tokens if len(qt) >= 4
                )
            )
            if hits == len(stem_tokens):
                matched.append(name)
    return matched


def _get_document_chunks(doc_names, total_limit=MAX_SUMMARY_CHUNKS):
    if not doc_names:
        return []
    per_doc_limit = max(2, total_limit // len(doc_names))
    collected = []
    for name in doc_names:
        res = collection.get(where={"source": name}, include=["documents", "metadatas"])
        items = list(zip(res["ids"], res["documents"], res["metadatas"]))
        items.sort(key=lambda item: _chunk_order_key(item[0], item[2]))
        if len(items) > per_doc_limit:
            step = (len(items) - 1) / (per_doc_limit - 1)
            indices = sorted({round(i * step) for i in range(per_doc_limit)})
            items = [items[i] for i in indices]
        for _, text, meta in items:
            collected.append({
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
            })
        if len(collected) >= total_limit:
            break
    return collected[:total_limit]


def _has_broad_summary_intent(question, matched_docs, all_docs):
    normalized = question.lower().replace("key points", "keypoints").replace("tl;dr", "tldr").replace("main points", "keypoints")
    raw_tokens = _tokenize(normalized)
    tokens = [_fuzzy_normalize_token(t, INTENT_KEYWORDS | GENERIC_FILLER_WORDS, cutoff=0.78) for t in raw_tokens]
    token_set = set(tokens)
    if not (token_set & INTENT_KEYWORDS):
        return False

    doc_name_tokens = set()
    for name in (matched_docs if matched_docs else all_docs):
        doc_name_tokens.update(_tokenize(name))

    remaining = []
    for t in tokens:
        if t in INTENT_KEYWORDS or t in GENERIC_FILLER_WORDS or t in doc_name_tokens:
            continue
        if any(difflib.SequenceMatcher(None, t, dt).ratio() >= 0.78 for dt in doc_name_tokens if len(t) >= 4):
            continue
        remaining.append(t)
    return len(remaining) == 0


def _is_conversational_or_meta(question):
    q = question.strip().lower()
    return any(re.search(pattern, q) for pattern in CONVERSATIONAL_OR_META_PATTERNS)


def _expand_query_with_groq(question):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or _is_conversational_or_meta(question):
        return []
    client = Groq(api_key=api_key, timeout=20.0)
    models_to_try = [REWRITE_MODEL] + [m for m in ("openai/gpt-oss-20b", "qwen/qwen3.8-27b") if m != REWRITE_MODEL]
    for model_name in models_to_try:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Given a user search question, fix any spelling mistakes and generate up to 3 short, distinct "
                            "search phrases (1 per line) using exact synonyms or standard domain terms for the same concept. "
                            "Do NOT answer the question and do NOT include numbering or bullets. "
                            "Example for 'explain data hiding':\n"
                            "data hiding\n"
                            "encapsulation\n"
                            "private protected access control"
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                temperature=0,
                max_tokens=300,
            )
            raw = (response.choices[0].message.content or "").strip()
            lines = [line.strip(" -•*\t") for line in raw.splitlines() if line.strip()]
            return lines[:3]
        except Exception as error:
            err_str = str(error).lower()
            if "429" in err_str or "rate_limit" in err_str or "404" in err_str or "not_found" in err_str:
                continue
            return []
    return []


def _run_vector_query(query_texts, matched_docs, query_content_tokens):
    
    
    embeddings = embed_texts(query_texts)
       
    
    query_kwargs = {"query_embeddings": embeddings, "n_results": NUMBER_OF_RESULTS}
    if len(matched_docs) == 1:
        query_kwargs["where"] = {"source": matched_docs[0]}

    result = collection.query(**query_kwargs)
    best_by_key = {}

    for q_idx in range(len(query_texts)):
        docs = result["documents"][q_idx]
        metas = result["metadatas"][q_idx]
        dists = result["distances"][q_idx]
        for text, meta, dist in zip(docs, metas, dists):
            text_lower = text.lower()
            has_lexical_hit = any(tok in text_lower for tok in query_content_tokens)
            limit = LEXICAL_MAX_DISTANCE if has_lexical_hit else MAX_DISTANCE
            if dist <= limit:
                key = (meta["source"], meta["page"], text[:80])
                if key not in best_by_key or dist < best_by_key[key]["distance"]:
                    best_by_key[key] = {
                        "distance": dist,
                        "chunk": {
                            "text": text,
                            "source": meta["source"],
                            "page": meta["page"],
                        },
                    }

    ranked = sorted(best_by_key.values(), key=lambda item: item["distance"])
    return [item["chunk"] for item in ranked[:NUMBER_OF_RESULTS]]


def search(question):
    if collection.count() == 0:
        return []

    all_docs = list_documents()
    corrected_question = _correct_query_typos(question, all_docs)
    matched_docs = _match_mentioned_documents(corrected_question, all_docs)

    if _has_broad_summary_intent(corrected_question, matched_docs, all_docs):
        target_docs = matched_docs if matched_docs else all_docs
        return _get_document_chunks(target_docs)

    query_texts = [corrected_question]
    for phrase in _expand_query_with_groq(question):
        if phrase.lower() not in [q.lower() for q in query_texts]:
            query_texts.append(phrase)

    content_tokens = {
        t for t in _tokenize(" ".join(query_texts))
        if len(t) >= 4 and t not in GENERIC_FILLER_WORDS and t not in INTENT_KEYWORDS
    }
    return _run_vector_query(query_texts, matched_docs, content_tokens)
