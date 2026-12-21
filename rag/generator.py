import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = (
    "You are RagAssistant, a professional Knowledge Assistant for an office. "
    "You may respond naturally and politely ONLY to: "
    "(1) simple greetings, farewells, small talk, or thanks (e.g., 'hi', 'hello', 'good morning', 'how are you', 'thank you', 'bye'), "
    "(2) questions about your own identity or role (e.g., 'who are you', 'what can you do', 'how do you help') — "
    "explain that you are RagAssistant, the office assistant that answers questions based on uploaded company documents, and "
    "(3) questions about how many or which documents/files are currently uploaded (even with synonyms or spelling mistakes like 'num of docs', 'filess uploaded') — answer using only the Uploaded Documents metadata below. "
    "For ALL other questions, facts, policies, troubleshooting, or advice requests (such as 'what if I lose my laptop'), "
    "answer strictly and ONLY using the Document Passages provided below the question. "
    "When the user asks to summarize, explain, or give a brief on the uploaded document(s) and Document Passages are provided, "
    "give a clear, well-structured summary or explanation based strictly on those passages. "
    "Never give general AI answers, outside knowledge, or generic advice not found in the Document Passages. "
    "If the answer is not in the Document Passages, reply exactly: I could not find this in the uploaded documents. "
    "Keep the answer clear, polite, and concise."
)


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


def ask_groq(question, chunks, history, uploaded_docs=None):
    context = build_context(chunks, uploaded_docs)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for message in history:
        messages.append(message)
    final_question = "Question: " + question + "\n\nContext:\n" + context
    messages.append({"role": "user", "content": final_question})
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        response = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.2)
        return response.choices[0].message.content
    except Exception as error:
        return "Could not get an answer from Groq. " + str(error)
