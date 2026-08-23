"""
app.py
------
Milestone 6: A simple web UI (using Streamlit) that ties together
everything built in Milestones 1-5.

Flow:
1. User uploads a PDF in the sidebar.
2. User clicks "Process Document" -> we save it, then run the full
   pipeline: extract text -> chunk -> embed -> store in FAISS
   (embed_store.process_pdf, from Milestone 3).
3. User types questions in a chat box -> we run the RAG pipeline
   (rag.answer_question, from Milestone 5) and show the answer with
   its sources (filename + page number).

Streamlit basics for beginners:
Streamlit re-runs this ENTIRE script from top to bottom every time the
user interacts with something (clicks a button, submits a chat message,
etc). Because of that, anything we want to "remember" between those
re-runs — like the chat history — must be stored in st.session_state,
which is a dictionary that survives across re-runs (for the same
browser session).
"""

import os

import streamlit as st

from embed_store import load_from_disk, process_pdf
from rag import answer_question

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄")

st.title("📄 Document Q&A")
st.caption(
    "Upload a PDF, then ask questions about it. Answers are grounded "
    "only in the document's content — if it's not in there, you'll be "
    "told so instead of getting a made-up answer."
)

# --- Session state setup (see docstring above for why we need this) ---
if "chat_history" not in st.session_state:
    # Each entry: {"role": "user"/"assistant", "content": str, "sources": list}
    st.session_state.chat_history = []

# --- Sidebar: upload + process a document ---
with st.sidebar:
    st.header("1. Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Process Document", type="primary"):
            # extract.py reads from a file PATH, so we first save the
            # uploaded file to disk (into the data/ folder).
            os.makedirs("data", exist_ok=True)
            save_path = os.path.join("data", uploaded_file.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Reading, chunking, and embedding your document..."):
                try:
                    summary = process_pdf(save_path)
                    st.session_state.chat_history = []  # start a fresh chat for the new document
                    st.success(
                        f"Processed '{uploaded_file.name}': "
                        f"{summary['num_pages']} page(s), "
                        f"{summary['num_chunks']} chunk(s)."
                    )
                except ValueError as e:
                    # Raised by process_pdf when a PDF has no extractable
                    # text (e.g. a scanned image with no text layer).
                    st.error(str(e))

    st.divider()

    # Tell the user whether a document is ready to be queried.
    index, metadata = load_from_disk()
    if index is not None and index.ntotal > 0:
        current_doc = metadata[0]["source"]
        st.info(f"Ready to answer questions about:\n\n**{current_doc}**")
    else:
        st.warning("No document processed yet. Upload a PDF and click "
                    "'Process Document' to get started.")

# --- Main area: chat-style question answering ---
st.header("2. Ask questions")

# Replay the conversation so far. On every re-run, Streamlit forgets
# what was on screen, so we redraw the full history from session_state.
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for s in message["sources"]:
                    st.write(f"- {s['source']}, page {s['page_number']}")

question = st.chat_input("Ask a question about the document...")

if question:
    index, metadata = load_from_disk()
    if index is None or index.ntotal == 0:
        st.error("Please upload and process a document first (see sidebar).")
    else:
        # Show the user's new message right away.
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # Run the RAG pipeline and show the answer.
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = answer_question(question)
                except RuntimeError as e:
                    # e.g. GROQ_API_KEY missing - show it as a message
                    # instead of crashing the app.
                    result = {"answer": f"Configuration error: {e}", "sources": []}

            st.write(result["answer"])
            if result["sources"]:
                with st.expander("Sources"):
                    for s in result["sources"]:
                        st.write(f"- {s['source']}, page {s['page_number']}")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })
