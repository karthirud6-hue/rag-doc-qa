"""
chunker.py
----------
Milestone 2: Split extracted page text into overlapping chunks.

Why chunk at all?
Embedding models and LLMs work best on small pieces of text (a paragraph
or two), not an entire page or document. If we feed a huge page of text
into the embedding model, we lose precision — the embedding becomes a
"blurry average" of everything on that page, and search results get worse.

Why overlapping?
If we cut text into strict non-overlapping blocks, we risk slicing a
sentence (or an important fact) right down the middle, splitting it
across two chunks so that neither chunk fully contains the answer.
Overlap means the end of one chunk repeats at the start of the next,
so an idea near a boundary still appears whole in at least one chunk.

Why keep page_number on every chunk?
Milestone requirement #10: answers must be returned WITH sources
(filename + page number). So every chunk we create must remember which
page it came from.
"""

from extract import extract_text_by_page


def chunk_text(text, chunk_size=700, chunk_overlap=100):
    """
    Splits a single string of text into overlapping chunks.

    Args:
        text (str): the text to split.
        chunk_size (int): target number of characters per chunk.
        chunk_overlap (int): how many characters from the end of one
            chunk are repeated at the start of the next chunk.

    Returns:
        list[str]: the text chunks, in order.
    """
    text = text.strip()
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break  # we've reached the end of the text, stop

        # Move the window forward, but step back by chunk_overlap
        # characters so the next chunk overlaps with this one.
        start = end - chunk_overlap

    return chunks


def chunk_pages(pages, chunk_size=700, chunk_overlap=100):
    """
    Splits every page's text (as returned by extract_text_by_page) into
    overlapping chunks, keeping track of which page each chunk came from.

    Args:
        pages (list[dict]): output of extract_text_by_page(), i.e.
            [{"page_number": 1, "text": "..."}, ...]
        chunk_size (int): target number of characters per chunk.
        chunk_overlap (int): overlap between consecutive chunks.

    Returns:
        list[dict]: one entry per chunk, e.g.
            {"chunk_id": 0, "page_number": 1, "text": "..."}
    """
    all_chunks = []
    chunk_id = 0

    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, chunk_overlap)
        for chunk in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "page_number": page["page_number"],
                "text": chunk
            })
            chunk_id += 1

    return all_chunks


# This block only runs when you execute this file directly,
# e.g. "python chunker.py data/sample.pdf"
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python chunker.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    pages = extract_text_by_page(pdf_path)
    chunks = chunk_pages(pages)

    print(f"Extracted {len(pages)} page(s), split into {len(chunks)} chunk(s).\n")

    for chunk in chunks:
        print(f"--- Chunk {chunk['chunk_id']} (page {chunk['page_number']}, "
              f"{len(chunk['text'])} chars) ---")
        preview = chunk["text"][:200]
        print(preview)
        if len(chunk["text"]) > 200:
            print("... (truncated)")
        print()
