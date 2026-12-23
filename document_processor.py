"""PDF text extraction and overlapping text chunking."""
from typing import Any
import fitz


def extract_pdf_pages(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    """Extract selectable text from uploaded PDFs, preserving filename and page."""
    pages = []
    for uploaded_file in uploaded_files:
        with fitz.open(stream=uploaded_file.getvalue(), filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append({
                        "text": page_text,
                        "source": uploaded_file.name,
                        "page": page_number,
                    })
    return pages


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Split text into character-based chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    cleaned_text = " ".join(text.split())
    chunks = []
    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break
        start = end - overlap

    return chunks


def build_document_chunks(
    pages: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:
    """Chunk each page and retain source metadata for citations."""
    all_chunks = []
    for page_data in pages:
        page_chunks = split_text_into_chunks(
            page_data["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )
        for chunk_number, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append({
                "text": chunk_text,
                "source": page_data["source"],
                "page": page_data["page"],
                "chunk": chunk_number,
            })
    return all_chunks
