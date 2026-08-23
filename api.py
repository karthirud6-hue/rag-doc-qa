"""
api.py
------
Milestone 7 (optional): A REST API exposing the same pipeline as app.py,
built with FastAPI. This lets any client (a frontend, a mobile app,
curl, another program) use this RAG system over HTTP instead of only
through the Streamlit UI.

Three endpoints, matching the three steps of the pipeline:
    POST /documents/upload   - upload a PDF file, save it on the server
    POST /documents/process  - extract/chunk/embed/store an uploaded PDF
    POST /ask                - ask a question, get a grounded answer + sources

FastAPI basics for beginners:
- We describe each request/response as a small Python class (built on
  Pydantic's BaseModel). FastAPI uses these to validate incoming data
  and to auto-generate interactive API docs.
- Run this file with uvicorn (see the bottom of this file, or the
  README) and visit http://localhost:8000/docs to try every endpoint
  from your browser, with no extra tools needed.
"""

import os

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from embed_store import load_from_disk, process_pdf
from rag import answer_question

app = FastAPI(title="Document Q&A (RAG) API")


# --- Request/response shapes -------------------------------------------

class UploadResponse(BaseModel):
    filename: str
    message: str


class ProcessRequest(BaseModel):
    filename: str


class ProcessResponse(BaseModel):
    filename: str
    num_pages: int
    num_chunks: int


class AskRequest(BaseModel):
    question: str
    k: int = 3


class Source(BaseModel):
    source: str
    page_number: int


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


# --- Endpoints -----------------------------------------------------------

@app.post("/documents/upload", response_model=UploadResponse)
def upload_document(file: UploadFile):
    """
    Saves an uploaded PDF to the data/ folder. Doesn't process it yet -
    call /documents/process afterwards to actually extract/chunk/embed it.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    os.makedirs("data", exist_ok=True)
    save_path = os.path.join("data", file.filename)
    with open(save_path, "wb") as f:
        f.write(file.file.read())

    return UploadResponse(filename=file.filename, message="Uploaded successfully.")


@app.post("/documents/process", response_model=ProcessResponse)
def process_document(request: ProcessRequest):
    """
    Runs the full pipeline (extract -> chunk -> embed -> store) on a PDF
    that was previously uploaded via /documents/upload.
    """
    pdf_path = os.path.join("data", request.filename)
    if not os.path.exists(pdf_path):
        raise HTTPException(
            status_code=404,
            detail=f"'{request.filename}' not found in data/. Upload it first "
                   f"via /documents/upload.",
        )

    try:
        summary = process_pdf(pdf_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return ProcessResponse(
        filename=request.filename,
        num_pages=summary["num_pages"],
        num_chunks=summary["num_chunks"],
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Answers a question using the most recently processed document.
    """
    index, _ = load_from_disk()
    if index is None or index.ntotal == 0:
        raise HTTPException(
            status_code=400,
            detail="No document has been processed yet. Call /documents/upload "
                   "then /documents/process first.",
        )

    try:
        result = answer_question(request.question, k=request.k)
    except RuntimeError as e:
        # e.g. GROQ_API_KEY missing
        raise HTTPException(status_code=500, detail=str(e))

    return AskResponse(answer=result["answer"], sources=result["sources"])


# This block only runs when you execute this file directly,
# e.g. "python api.py". You can also run it via:
#   uvicorn api:app --reload
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
