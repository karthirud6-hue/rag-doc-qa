"""
embed_store.py
---------------
Milestone 3: Turn text chunks into embeddings (numbers that capture meaning)
and store them in a FAISS index so we can search them later.

What is an "embedding"?
It's a list of numbers (a vector) that represents the MEANING of a piece
of text. Similar sentences get similar vectors. We use a small, free,
local model called "all-MiniLM-L6-v2" (from sentence-transformers /
HuggingFace) to turn text into these vectors — no API key needed.

What is FAISS?
FAISS (Facebook AI Similarity Search) is a library for quickly finding
the "closest" vectors to a given vector. Once every chunk has an
embedding, we can embed a user's QUESTION the same way and ask FAISS
"which stored chunks have embeddings closest to this one?" — those are
the chunks most likely to contain the answer.
"""

import json
import os

# Some Windows machines (antivirus/corporate proxies doing HTTPS
# inspection) present certificates that Python's bundled CA list
# rejects, even though Windows itself trusts them. truststore makes
# Python use Windows' own certificate trust store instead, so
# downloading the embedding model below doesn't fail with an SSL
# error. It's only needed on machines with this problem (and only
# installed as an optional dependency), so we skip it quietly
# everywhere else - e.g. on Streamlit Cloud's Linux servers.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import chunk_pages
from extract import extract_text_by_page

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Default location where we save the FAISS index + chunk metadata on disk.
STORAGE_DIR = "storage"
INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"

# The embedding model is somewhat slow to load, so we load it once and
# reuse it (rather than reloading it every time we embed something).
_model = None


def get_embedding_model():
    """
    Loads (and caches) the sentence-transformers embedding model.
    """
    global _model
    if _model is None:
        print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' "
              f"(first time may take a minute to download)...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts):
    """
    Converts a list of strings into a 2D numpy array of embeddings,
    one row per string. Embeddings are L2-normalized so that a simple
    "dot product" search behaves like cosine similarity.

    Args:
        texts (list[str])

    Returns:
        np.ndarray of shape (len(texts), embedding_dim), dtype float32
    """
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # makes dot product == cosine similarity
        show_progress_bar=False,
    )
    return np.array(embeddings, dtype="float32")


def build_faiss_index(embeddings):
    """
    Builds a FAISS index from an array of embeddings.

    We use IndexFlatIP ("Inner Product"): a simple, exact index that
    compares a query vector against every stored vector. Since our
    embeddings are normalized, inner product == cosine similarity,
    which is a good measure of "how similar in meaning" two texts are.

    Args:
        embeddings (np.ndarray): shape (num_chunks, embedding_dim)

    Returns:
        faiss.IndexFlatIP
    """
    embedding_dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(embeddings)
    return index


def process_pdf(pdf_path, storage_dir=STORAGE_DIR):
    """
    Full pipeline for one PDF: extract text -> chunk it -> embed chunks
    -> build a FAISS index -> save the index + chunk metadata to disk.

    This OVERWRITES any previously stored index. This learning project
    works with one document at a time; see README for how you'd extend
    this to support multiple documents at once.

    Args:
        pdf_path (str): path to the PDF file to process.
        storage_dir (str): folder to save the FAISS index + metadata in.

    Returns:
        dict: a small summary, e.g. {"num_pages": 2, "num_chunks": 5}
    """
    source_filename = os.path.basename(pdf_path)

    pages = extract_text_by_page(pdf_path)
    chunks = chunk_pages(pages)

    if not chunks:
        raise ValueError(f"No extractable text found in '{pdf_path}'. "
                          f"Is it a scanned/image-only PDF?")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    index = build_faiss_index(embeddings)

    # Metadata: everything about each chunk EXCEPT the raw embedding
    # numbers (those live inside the FAISS index itself, addressed by
    # row position, i.e. metadata[i] describes embeddings[i]).
    metadata = []
    for chunk in chunks:
        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "source": source_filename,
            "text": chunk["text"],
        })

    save_to_disk(index, metadata, storage_dir)

    return {"num_pages": len(pages), "num_chunks": len(chunks)}


def save_to_disk(index, metadata, storage_dir=STORAGE_DIR):
    """
    Saves a FAISS index and its matching chunk metadata to disk so we
    don't have to re-embed everything every time we start the program.
    """
    os.makedirs(storage_dir, exist_ok=True)

    index_path = os.path.join(storage_dir, INDEX_FILENAME)
    metadata_path = os.path.join(storage_dir, METADATA_FILENAME)

    faiss.write_index(index, index_path)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_from_disk(storage_dir=STORAGE_DIR):
    """
    Loads a previously saved FAISS index and chunk metadata from disk.

    Returns:
        (faiss.Index, list[dict]) or (None, None) if nothing is saved yet.
    """
    index_path = os.path.join(storage_dir, INDEX_FILENAME)
    metadata_path = os.path.join(storage_dir, METADATA_FILENAME)

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        return None, None

    index = faiss.read_index(index_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata


# This block only runs when you execute this file directly,
# e.g. "python embed_store.py data/sample.pdf"
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python embed_store.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    summary = process_pdf(pdf_path)

    print(f"\nDone! Processed '{pdf_path}':")
    print(f"  - {summary['num_pages']} page(s)")
    print(f"  - {summary['num_chunks']} chunk(s) embedded and stored")
    print(f"  - Saved to '{STORAGE_DIR}/{INDEX_FILENAME}' and "
          f"'{STORAGE_DIR}/{METADATA_FILENAME}'")

    # Quick sanity check: load it back and confirm counts match.
    index, metadata = load_from_disk()
    print(f"\nVerification: reloaded index has {index.ntotal} vector(s), "
          f"{len(metadata)} metadata entries.")
