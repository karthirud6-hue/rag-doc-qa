"""
rag.py
------
Milestone 5: Combine retrieval (Milestone 4) with an LLM to produce a
grounded, cited answer. This is the "Generation" half of Retrieval-
Augmented Generation (RAG).

LLM backend: Groq's free-tier API (https://console.groq.com).
Groq hosts open models (like Llama 3.3) and serves them very fast, for
free within generous rate limits. You need a free API key.

THE GUARDRAIL (the most important part of this file):
LLMs love to "fill in the blanks" with plausible-sounding but made-up
information. To stop that, we do TWO things:
  1. Prompt-level guardrail: we explicitly instruct the model to say
     "I cannot find this in the document." if the answer isn't in the
     retrieved context, and to never use outside knowledge.
  2. Retrieval-level guardrail: if the best-matching chunk's similarity
     score is too low (meaning nothing relevant was even found), we
     skip calling the LLM entirely and return the "cannot find" message
     ourselves. This protects us even if the model ignores rule #1.
"""

import os
import re

# See embed_store.py for why this is needed: on some Windows machines,
# Python's bundled CA list rejects certificates that Windows itself
# trusts, which would otherwise break the call to Groq's API below.
# Only installed/needed on machines with this problem, so we skip it
# quietly everywhere else - e.g. on Streamlit Cloud's Linux servers.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests
from dotenv import load_dotenv

from retriever import retrieve

load_dotenv()  # reads GROQ_API_KEY (and anything else) from a .env file

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# If the top retrieved chunk scores below this, we assume the document
# doesn't actually contain the answer and skip calling the LLM.
# (Recall from Milestone 4: an on-topic question scored ~0.79, an
# off-topic one scored ~0.03 — 0.3 sits safely between the two.)
SIMILARITY_THRESHOLD = 0.3

CANNOT_FIND_MESSAGE = "I cannot find this in the document."

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions using ONLY the context below, which was extracted from a document.

Rules:
- Only use information found in the context. Do not use any outside knowledge.
- If the answer is not contained in the context, respond with EXACTLY this sentence and nothing else: "{cannot_find_message}"
- Be concise and answer directly.

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks):
    """
    Joins retrieved chunks into a single text block for the prompt,
    labeling each one with its source and page so the model (and we)
    can trace where information came from.
    """
    parts = []
    for chunk in chunks:
        parts.append(
            f"[Source: {chunk['source']}, Page {chunk['page_number']}]\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def call_groq(prompt):
    """
    Sends a prompt to Groq's chat completion API and returns the model's
    reply as a plain string.
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Create a free key at "
            "https://console.groq.com/keys and put it in a .env file:\n"
            "    GROQ_API_KEY=your_key_here"
        )

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,  # 0 = deterministic, stick to the facts, no creativity
    }

    response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
    if not response.ok:
        # Turn Groq's error response into a readable message instead of a
        # bare crash, so the problem shows up right in the app/terminal
        # instead of only in server logs.
        raise RuntimeError(
            f"Groq API request failed (HTTP {response.status_code}): {response.text}"
        )

    data = response.json()
    content = data["choices"][0]["message"]["content"]
    return strip_thinking(content).strip()


def strip_thinking(text):
    """
    Some Groq models (e.g. qwen/qwen3.6-27b) are "reasoning" models: they
    think out loud in a <think>...</think> block before their real
    answer. We only want the real answer, so we remove that block.
    Models that don't use this style are unaffected (nothing to strip).
    """
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def answer_question(question, k=3):
    """
    The full RAG pipeline: retrieve relevant chunks, apply the guardrail,
    and (if appropriate) ask the LLM to answer using only that context.

    Args:
        question (str): the user's natural-language question.
        k (int): how many chunks to retrieve as context.

    Returns:
        dict: {
            "answer": str,
            "sources": list[dict],  # [{"source": ..., "page_number": ...}, ...]
        }
        "sources" is empty when we could not find a relevant answer.
    """
    chunks = retrieve(question, k=k)

    # Guardrail #2 (retrieval-level): nothing stored, or nothing relevant.
    if not chunks or chunks[0]["score"] < SIMILARITY_THRESHOLD:
        return {"answer": CANNOT_FIND_MESSAGE, "sources": []}

    context = build_context(chunks)
    prompt = PROMPT_TEMPLATE.format(
        cannot_find_message=CANNOT_FIND_MESSAGE,
        context=context,
        question=question,
    )

    answer = call_groq(prompt)

    # Guardrail #1 check: if the model itself said it couldn't find the
    # answer, don't attach sources — there's nothing to cite.
    if CANNOT_FIND_MESSAGE.lower() in answer.lower():
        return {"answer": CANNOT_FIND_MESSAGE, "sources": []}

    # De-duplicate sources (a document might contribute the same
    # page more than once if two chunks came from it).
    seen = set()
    sources = []
    for chunk in chunks:
        key = (chunk["source"], chunk["page_number"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": chunk["source"], "page_number": chunk["page_number"]})

    return {"answer": answer, "sources": sources}


# This block only runs when you execute this file directly,
# e.g. "python rag.py" for an interactive prompt, or
# "python rag.py "how many sick leave days do I get?""
if __name__ == "__main__":
    import sys

    def show_answer(question):
        result = answer_question(question)
        print(f"\nQ: {question}")
        print(f"A: {result['answer']}")
        if result["sources"]:
            print("Sources:")
            for s in result["sources"]:
                print(f"  - {s['source']}, page {s['page_number']}")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        show_answer(question)
    else:
        print("Interactive RAG test. Type a question, or 'quit' to exit.")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in ("quit", "exit", ""):
                break
            show_answer(question)
