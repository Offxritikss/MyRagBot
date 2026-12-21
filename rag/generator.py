import os
import re
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
NOT_FOUND_MESSAGE = "I could not find this in the uploaded documents."
VALID_ROUTES = {
    "greeting_or_meta",
    "style_instruction",
    "followup",
    "unclear",
    "document_question",
}

ROUTER_PROMPT = (
    "You are a message router for RagAssistant, an office document-grounded chatbot.\n"
    "Given the recent conversation history and the user's latest message, decide ONE route and optionally a standalone search query.\n\n"
    "Routes:\n"
    "1. greeting_or_meta: Simple greetings, farewells, thanks, small talk ('hi', 'hello', 'thanks', 'bye'), "
    "questions about the assistant ('who are you', 'what can you do'), or questions about how many / which documents are uploaded.\n"
    "2. style_instruction: An instruction about how to reformat, rewrite, shorten, simplify, translate, or illustrate the PREVIOUS assistant answer "
    "(e.g., 'explain in fyi', 'explain simply', 'shorter', 'in brief', 'in points', 'bullet points', 'give an example', 'make it formal', 'translate to spanish') "
    "WITHOUT asking about a new topic. Only valid when there is a previous assistant answer.\n"
    "3. followup: A short or context-dependent follow-up question referencing earlier messages "
    "(e.g., 'and passwords?', 'and the helpdesk?', 'what about the other one?', 'what are the deadlines for it?') "
    "where the topic can be resolved from the conversation history. Rewrite it into a clear, standalone search question in QUERY.\n"
    "4. unclear: ONLY an incomplete fragment, dangling pronoun, or style instruction that cannot stand alone even with the conversation history "
    "(e.g., 'what about the other one?' when no two choices exist in history, 'that one?', or 'shorter' / 'explain simply' when there is NO previous assistant answer). "
    "NEVER mark a complete factual or general question (such as 'who won the cricket match?' or 'what is the capital of France?') as unclear.\n"
    "5. document_question: Any standalone or complete question or request for information (including out-of-scope factual questions like 'who won the cricket match?', "
    "policy questions, or summary/overview requests like 'summarize' or 'brief about <doc>').\n\n"
    "Reply ONLY in these exact 2 lines:\n"
    "ROUTE: <one of greeting_or_meta, style_instruction, followup, unclear, document_question>\n"
    "QUERY: <standalone search question if followup or document_question, otherwise NONE>"
)

DOC_SYSTEM_PROMPT = (
    "You are RagAssistant, a professional Knowledge Assistant for an office. "
    "Answer the question strictly and ONLY using the Document Passages provided below the question. "
    "When the user asks to summarize, explain, or give a brief on the uploaded document(s) and Document Passages are provided, "
    "give a clear, well-structured summary or explanation based strictly on those passages. "
    "Never give general AI answers, outside knowledge, or generic advice not found in the Document Passages. "
    f"If the answer is not in the Document Passages, reply exactly: {NOT_FOUND_MESSAGE} "
    "Keep the answer clear, polite, and concise."
)

META_SYSTEM_PROMPT = (
    "You are RagAssistant, a professional Knowledge Assistant for an office. "
    "Respond naturally and politely to greetings, farewells, thanks, and questions about your identity/role "
    "(explain that you are RagAssistant, the office assistant that answers questions based on uploaded company documents). "
    "If the user asks how many or which documents are uploaded, answer strictly using the Uploaded Documents metadata provided. "
    "Keep the answer clear, polite, and concise."
)

REWRITE_SYSTEM_PROMPT = (
    "You are RagAssistant, a professional Knowledge Assistant for an office. "
    "The user gave an instruction about your previous answer (such as 'explain in fyi', 'explain simply', "
    "'shorter', 'in points', 'give an example', or 'translate'). "
    "Rewrite or adapt the previous answer to follow the user's instruction while staying completely faithful to the "
    "previous answer and the Document Passages provided below. "
    "Do NOT invent new company policies or outside facts, and NEVER say 'I could not find this in the uploaded documents.'"
)

CLARIFY_SYSTEM_PROMPT = (
    "You are RagAssistant, a professional Knowledge Assistant for an office. "
    "The user's message is too short or unclear to act on directly. "
    "Ask ONE short, polite clarifying question (for example: 'Do you want a short summary of the previous answer, or are you asking about a specific topic in your documents?'). "
    "Never say 'I could not find this in the uploaded documents.'"
)


def _call_groq(messages, temperature=0.2, max_tokens=None):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=30.0)
    models_to_try = [MODEL] + [m for m in FALLBACK_MODELS if m != MODEL]
    last_error = None
    for model_name in models_to_try:
        try:
            kwargs = {"model": model_name, "messages": messages, "temperature": temperature}
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            response = client.chat.completions.create(**kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as error:
            last_error = error
            err_str = str(error).lower()
            if "429" in err_str or "rate_limit" in err_str or "404" in err_str or "not_found" in err_str:
                continue
            break
    return "Could not get an answer from Groq. " + str(last_error)


def _has_usable_previous_answer(history):
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            content = (msg.get("content") or "").strip()
            return bool(content) and content != NOT_FOUND_MESSAGE
    return False


def route_message(question, history):
    """Classify the user's message using the last 3-5 messages before searching."""
    recent_history = history[-5:] if history else []
    history_lines = []
    for msg in recent_history:
        role_label = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role_label}: {msg.get('content', '')}")
    history_block = "\n".join(history_lines) if history_lines else "(no prior messages)"

    raw = _call_groq(
        [
            {"role": "system", "content": ROUTER_PROMPT},
            {
                "role": "user",
                "content": f"Conversation History:\n{history_block}\n\nLatest User Message: {question}",
            },
        ],
        temperature=0,
        max_tokens=512,
    )

    route = "document_question"
    query = question

    route_match = re.search(r"^ROUTE:\s*([a-z_]+)", raw, re.IGNORECASE | re.MULTILINE)
    if route_match:
        candidate = route_match.group(1).strip().lower()
        if candidate in VALID_ROUTES:
            route = candidate

    query_match = re.search(r"^QUERY:\s*(.+)$", raw, re.IGNORECASE | re.MULTILINE)
    if query_match:
        parsed_query = query_match.group(1).strip()
        if parsed_query and parsed_query.upper() != "NONE":
            query = parsed_query

    if route == "style_instruction" and not _has_usable_previous_answer(recent_history):
        route = "unclear"

    return {"route": route, "query": query}


def build_context(chunks, uploaded_docs=None):
    docs = uploaded_docs if uploaded_docs is not None else []
    docs_summary = (
        f"Uploaded Documents Count: {len(docs)}\n"
        f"Uploaded Document Names: {', '.join(docs) if docs else 'None'}\n\n"
    )
    if len(chunks) == 0:
        return docs_summary + "Document Passages:\nNo relevant passages were found."
    context = docs_summary + "Document Passages:\n"
    for chunk in chunks:
        context = context + "[File: " + chunk["source"] + ", Page: " + str(chunk["page"]) + "]\n"
        context = context + chunk["text"] + "\n\n"
    return context


def answer_greeting_or_meta(question, history, uploaded_docs=None):
    docs = uploaded_docs if uploaded_docs is not None else []
    docs_summary = (
        f"Uploaded Documents Count: {len(docs)}\n"
        f"Uploaded Document Names: {', '.join(docs) if docs else 'None'}"
    )
    messages = [{"role": "system", "content": META_SYSTEM_PROMPT}]
    for message in history[-5:]:
        messages.append(message)
    messages.append({"role": "user", "content": f"{question}\n\n{docs_summary}"})
    return _call_groq(messages, temperature=0.2)


def rewrite_previous_answer(question, history, last_sources=None):
    context = build_context(last_sources or [])
    messages = [{"role": "system", "content": REWRITE_SYSTEM_PROMPT}]
    for message in history[-5:]:
        messages.append(message)
    messages.append(
        {
            "role": "user",
            "content": f"Instruction: {question}\n\nReference Context:\n{context}",
        }
    )
    return _call_groq(messages, temperature=0.2)


def ask_clarification(question, history):
    messages = [{"role": "system", "content": CLARIFY_SYSTEM_PROMPT}]
    for message in history[-5:]:
        messages.append(message)
    messages.append({"role": "user", "content": question})
    return _call_groq(messages, temperature=0.2)


def ask_groq(question, chunks, history, uploaded_docs=None):
    if not chunks:
        return NOT_FOUND_MESSAGE
    context = build_context(chunks, uploaded_docs)
    messages = [{"role": "system", "content": DOC_SYSTEM_PROMPT}]
    for message in history[-5:]:
        messages.append(message)
    final_question = "Question: " + question + "\n\nContext:\n" + context
    messages.append({"role": "user", "content": final_question})
    return _call_groq(messages, temperature=0.2)
