"""
extract.py
----------
Milestone 1: Extract text from a PDF file, page by page.

Why page-by-page and not "all text as one blob"?
Because later (Milestone 7 requirement #10) we need to tell the user
WHICH PAGE an answer came from. So we keep track of page numbers
right from the start.
"""

from pypdf import PdfReader


def extract_text_by_page(pdf_path):
    """
    Reads a PDF file and returns a list of dictionaries, one per page.

    Each dictionary looks like:
        {"page_number": 1, "text": "...text found on page 1..."}

    Args:
        pdf_path (str): path to the PDF file on disk.

    Returns:
        list[dict]: one entry per page, in order.
    """
    reader = PdfReader(pdf_path)

    pages = []
    for i, page in enumerate(reader.pages):
        page_number = i + 1  # humans count pages from 1, not 0
        text = page.extract_text() or ""  # extract_text() can return None on empty pages
        pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    return pages


# This block only runs when you execute this file directly,
# e.g. "python extract.py data/sample.pdf"
# It will NOT run if this file is just imported by another script.
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python extract.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    pages = extract_text_by_page(pdf_path)

    print(f"Extracted {len(pages)} page(s) from: {pdf_path}\n")

    for page in pages:
        print(f"--- Page {page['page_number']} ---")
        preview = page["text"][:300]  # only show first 300 characters
        print(preview)
        if len(page["text"]) > 300:
            print("... (truncated)")
        print()
