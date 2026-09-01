# LINK https://rag-doc-app-bh2h2gifwjaayafixwmv5x.streamlit.app/
# Document Q&A (RAG)

Upload a PDF, ask questions about it in plain English, and get answers
grounded only in that document — with page-level citations. If the
document doesn't contain the answer, the system says so instead of
making something up.

Built entirely with free/local components: no OpenAI key required.

- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`), runs locally
- **Vector search:** FAISS
- **PDF extraction:** `pypdf`
- **Answer generation:** Groq's free-tier API (fast, hosted, no cost)
- **UI:** Streamlit
- **API:** FastAPI (optional)

## How it works (RAG in one paragraph)

A PDF's text is split into overlapping chunks, and each chunk is turned
into an embedding (a vector of numbers representing its meaning) and
stored in a FAISS index. When you ask a question, the question is
embedded the same way, and FAISS finds the chunks whose meaning is
closest to it. Those chunks are handed to an LLM along with your
question and a strict instruction: *answer using only this context, or
say you can't find it.* That's Retrieval-Augmented Generation — the LLM
never answers from its own general knowledge, only from what was
retrieved.

## Project structure

```
extract.py       Milestone 1 - extract text from a PDF, page by page
chunker.py        Milestone 2 - split page text into overlapping chunks
embed_store.py    Milestone 3 - embed chunks, build/save a FAISS index
retriever.py      Milestone 4 - embed a question, search the index
rag.py            Milestone 5 - build the RAG prompt, call the LLM, guardrail
app.py            Milestone 6 - Streamlit UI (upload, process, chat)
api.py            Milestone 7 - FastAPI REST endpoints (optional)
data/             uploaded PDFs get saved here
storage/          the saved FAISS index + chunk metadata (gitignored)
```

Each of `extract.py` / `chunker.py` / `embed_store.py` / `retriever.py`
/ `rag.py` can also be run directly from the command line to test that
one piece in isolation — see "Testing each piece" below.

## Setup

**1. Create and activate a virtual environment** (Python 3.10+; this
project was built and tested on Python 3.13):

```bash
python -m venv venv

# Windows (Git Bash):
source venv/Scripts/activate
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate
```

**2. Install dependencies:**

```bash
pip install -r requirements.txt
```

The first time you run anything that uses embeddings, `sentence-transformers`
will download the `all-MiniLM-L6-v2` model (~90MB) from HuggingFace.
After that, it's cached locally and works offline.

**3. Get a free Groq API key** (used to generate answers):

1. Go to https://console.groq.com and sign up (free, no credit card).
2. Click **API Keys** → **Create API Key**, and copy it.

**4. Set up your `.env` file:**

```bash
cp .env.example .env
```

Open `.env` and paste your key:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

Never commit `.env` or share this key — it's already excluded via `.gitignore`.

By default the app uses the `llama-3.3-70b-versatile` model. You can
override this with a `GROQ_MODEL` line in `.env` — see
[a note on reasoning models](#a-note-on-reasoning-models-eg-qwen) below
if you pick a "thinking" model.

## Running the app

**Streamlit UI** (the main way to use this):

```bash
streamlit run app.py
```

Opens in your browser (usually `http://localhost:8501`). Upload a PDF
in the sidebar, click **Process Document**, then ask questions in the
chat box at the bottom.

**FastAPI REST API** (optional, Milestone 7):

```bash
uvicorn api:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs where you
can try every endpoint from the browser. Endpoints:
- `POST /documents/upload` — upload a PDF
- `POST /documents/process` — process an uploaded PDF (extract/chunk/embed/store)
- `POST /ask` — ask a question, get `{"answer": ..., "sources": [...]}`

## Testing each piece

Every core file has a small CLI you can run directly, useful for
understanding or debugging one step at a time:

```bash
# Milestone 1: see extracted text per page
python extract.py data/sample.pdf

# Milestone 2: see how the text gets chunked
python chunker.py data/sample.pdf

# Milestone 3: embed + build + save the FAISS index
python embed_store.py data/sample.pdf

# Milestone 4: try similarity search (interactive if no question given)
python retriever.py "how many days of sick leave do employees get?"
python retriever.py

# Milestone 5: full RAG pipeline, answer + sources (needs GROQ_API_KEY)
python rag.py "how many days of sick leave do employees get?"
python rag.py
```

A sample PDF (`data/sample.pdf`, a fake company leave policy) is
included so you can try all of this immediately.

## Design notes

- **Single document at a time.** Processing a new PDF overwrites the
  previous one's index. This matches "user uploads a PDF" from the
  project brief; supporting multiple accumulated documents would mean
  loading the existing index and appending to it instead of overwriting.
- **The guardrail is two layers**, not just a prompt instruction:
  1. If the best-matching chunk's similarity score is below `0.3`
     (see `SIMILARITY_THRESHOLD` in `rag.py`), we never even call the
     LLM — we already know nothing relevant was found.
  2. The prompt itself instructs the model to say
     *"I cannot find this in the document."* if the context doesn't
     answer the question, and to never use outside knowledge.
- **Cited sources are every chunk given to the LLM as context**, not
  just the ones it actually used in its answer. Simpler to implement,
  and still accurate (those pages really were provided) — just
  sometimes cites a page that wasn't strictly needed.

### A note on reasoning models (e.g. Qwen)

Some Groq models (like `qwen/qwen3.6-27b`) are "reasoning" models: they
think out loud in a `<think>...</think>` block before their real
answer. `rag.py` automatically strips this out (see `strip_thinking()`)
so only the final answer is used — this works whether you pick a plain
instruct model or a reasoning one.

## Troubleshooting

**SSL certificate errors on Windows** (`CERTIFICATE_VERIFY_FAILED`):
some antivirus or corporate networks inspect HTTPS traffic with a
certificate that Python's bundled CA list rejects, even though Windows
itself trusts it. This project includes `truststore`, which makes
Python defer to Windows' own trust decisions — already wired into
`embed_store.py` and `rag.py`. If you still see this error elsewhere,
the same fix (`truststore.inject_into_ssl()` called before any network
code) can be added there too.

**`GROQ_API_KEY is not set` error:** make sure you created `.env` from
`.env.example` and pasted in a real key (see Setup step 4).

**"No extractable text found" when processing a PDF:** the PDF is
likely a scanned image with no real text layer (pypdf can only read
actual text, not pictures of text). You'd need OCR for that, which is
outside this project's scope. This is my AI Internship's training project.
## AUTHOR - RUDHRA KARTHIKEYAN
