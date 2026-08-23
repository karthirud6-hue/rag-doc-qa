"""
retriever.py
-------------
Milestone 4: Given a natural-language question, find the most relevant
stored chunks.

How does this work?
1. We embed the QUESTION using the exact same model we used for the
   chunks (all-MiniLM-L6-v2). This turns the question into a vector on
   the same "meaning map" as the chunks.
2. We ask FAISS: "which stored chunk vectors are closest to this
   question vector?" This is called a similarity search.
3. We return the top-k closest chunks, together with a similarity score
   and their page/source metadata, so we know WHERE the answer might be.

This file does NOT generate an answer yet — that's Milestone 5. This
step only finds the raw material (relevant chunks) that the LLM will
later read to answer the question.
"""

from embed_store import embed_texts, load_from_disk, STORAGE_DIR


def retrieve(question, k=3, storage_dir=STORAGE_DIR):
    """
    Finds the top-k chunks most relevant to a question.

    Args:
        question (str): the user's natural-language question.
        k (int): how many chunks to return.
        storage_dir (str): folder where the FAISS index + metadata live.

    Returns:
        list[dict]: up to k entries, each like:
            {
                "score": 0.83,          # similarity, higher = more relevant
                "page_number": 1,
                "source": "sample.pdf",
                "text": "...chunk text..."
            }
        Sorted from most to least relevant. Empty list if no document
        has been processed yet.
    """
    index, metadata = load_from_disk(storage_dir)

    if index is None or index.ntotal == 0:
        return []

    # Don't ask for more results than there are chunks stored.
    k = min(k, index.ntotal)

    question_embedding = embed_texts([question])  # shape (1, embedding_dim)
    scores, positions = index.search(question_embedding, k)

    # index.search returns 2D arrays (one row per query); we only sent
    # one question, so we look at row 0.
    scores = scores[0]
    positions = positions[0]

    results = []
    for score, position in zip(scores, positions):
        if position == -1:
            continue  # FAISS pads with -1 if fewer than k matches exist
        chunk = metadata[position]
        results.append({
            "score": float(score),
            "page_number": chunk["page_number"],
            "source": chunk["source"],
            "text": chunk["text"],
        })

    return results


# This block only runs when you execute this file directly,
# e.g. "python retriever.py" for an interactive prompt, or
# "python retriever.py "how many sick leave days do I get?""
if __name__ == "__main__":
    import sys

    index, metadata = load_from_disk()
    if index is None:
        print("No processed document found. Run embed_store.py on a PDF first, "
              "e.g.:\n    python embed_store.py data/sample.pdf")
        sys.exit(1)

    def show_results(question):
        results = retrieve(question, k=3)
        if not results:
            print("No results found.")
            return
        print(f"\nTop {len(results)} result(s) for: \"{question}\"\n")
        for i, r in enumerate(results, start=1):
            print(f"[{i}] score={r['score']:.3f}  "
                  f"source={r['source']}  page={r['page_number']}")
            preview = r["text"][:250]
            print(f"    {preview}{'...' if len(r['text']) > 250 else ''}\n")

    if len(sys.argv) > 1:
        # Question passed as a command-line argument.
        question = " ".join(sys.argv[1:])
        show_results(question)
    else:
        # No question given: drop into an interactive loop.
        print("Interactive retrieval test. Type a question, or 'quit' to exit.")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in ("quit", "exit", ""):
                break
            show_results(question)
