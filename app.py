"""
IntelliFlow — PDF Document Question Answering with RAG

What this app does:
1. Accepts one or more PDF documents.
2. Extracts text page by page.
3. Splits the text into overlapping chunks.
4. Creates embeddings using Sentence Transformers.
5. Stores/searches embeddings with FAISS.
6. Retrieves relevant chunks for a user's question.
7. Sends the retrieved context to a locally running Ollama LLM.
8. Displays the answer and the source document/page references.

Run:
    streamlit run app.py

Requirements:
    Python 3.10+
    Ollama installed and running locally
    A model pulled in Ollama, e.g. `ollama pull llama3.2:3b`
"""

from __future__ import annotations

import os
from typing import Any

import faiss
import fitz  # PyMuPDF
import numpy as np
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

APP_NAME = "IntelliFlow"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL",
    "http://localhost:11434/api/chat"
)

# These values are deliberately kept simple so they can be adjusted easily.
DEFAULT_CHUNK_SIZE = 1000       # Approximate number of characters per chunk
DEFAULT_CHUNK_OVERLAP = 150    # Shared characters between neighbouring chunks
DEFAULT_TOP_K = 4              # Number of chunks to retrieve for each question


# ---------------------------------------------------------------------------
# PDF extraction and text chunking
# ---------------------------------------------------------------------------

def extract_pdf_pages(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    """
    Extract selectable text from each uploaded PDF page.

    Each returned item contains:
        - text: extracted page text
        - source: original PDF filename
        - page: 1-based page number

    Note:
        Image-only/scanned PDFs may return little or no text. OCR would be
        needed for those files; this starter application does not perform OCR.
    """
    pages: list[dict[str, Any]] = []

    for uploaded_file in uploaded_files:
        # PyMuPDF can open a PDF from its in-memory bytes.
        pdf_bytes = uploaded_file.getvalue()

        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()

                # Skip blank pages so they do not create empty chunks.
                if page_text:
                    pages.append({
                        "text": page_text,
                        "source": uploaded_file.name,
                        "page": page_number
                    })

    return pages


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[str]:
    """
    Split text into overlapping character-based chunks.

    Overlap helps preserve context when a sentence or topic crosses a
    chunk boundary. This is a simple baseline splitter; production systems
    may use token-aware or structure-aware splitting.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    cleaned_text = " ".join(text.split())
    chunks: list[str] = []

    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Move forward while retaining the requested overlap.
        if end == text_length:
            break

        start = end - overlap

    return chunks


def build_document_chunks(
    pages: list[dict[str, Any]],
    chunk_size: int,
    overlap: int
) -> list[dict[str, Any]]:
    """
    Convert extracted PDF pages into chunks and preserve source metadata.
    Metadata is later used to show citations in the user interface.
    """
    all_chunks: list[dict[str, Any]] = []

    for page_data in pages:
        page_chunks = split_text_into_chunks(
            page_data["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_number, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append({
                "text": chunk_text,
                "source": page_data["source"],
                "page": page_data["page"],
                "chunk": chunk_number
            })

    return all_chunks


# ---------------------------------------------------------------------------
# Embedding model and FAISS vector index
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model(model_name: str) -> SentenceTransformer:
    """
    Load and cache the embedding model.

    Streamlit's cache_resource prevents the model from being reloaded every
    time the user interacts with the app.
    """
    return SentenceTransformer(model_name)


def create_faiss_index(
    chunks: list[dict[str, Any]],
    embedding_model: SentenceTransformer
) -> tuple[faiss.Index, np.ndarray]:
    """
    Generate one embedding per chunk and add the vectors to a FAISS index.

    Embeddings are L2-normalized. With normalized vectors, inner-product
    similarity is equivalent to cosine similarity.
    """
    chunk_texts = [item["text"] for item in chunks]

    embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # FAISS expects a 2D float32 NumPy array.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    vector_dimension = embeddings.shape[1]

    # IndexFlatIP performs exact inner-product search.
    index = faiss.IndexFlatIP(vector_dimension)
    index.add(embeddings)

    return index, embeddings


def retrieve_relevant_chunks(
    question: str,
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    embedding_model: SentenceTransformer,
    top_k: int = DEFAULT_TOP_K
) -> list[dict[str, Any]]:
    """
    Embed the question and retrieve the top-k most similar document chunks.
    """
    question_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_vector = np.asarray(question_vector, dtype=np.float32)

    # Do not request more results than the number of indexed chunks.
    number_to_retrieve = min(top_k, index.ntotal)

    scores, indices = index.search(
        question_vector,
        number_to_retrieve
    )

    retrieved: list[dict[str, Any]] = []

    for score, chunk_index in zip(scores[0], indices[0]):
        # FAISS can return -1 when there are not enough indexed results.
        if chunk_index < 0:
            continue

        result = chunks[int(chunk_index)].copy()
        result["similarity_score"] = float(score)
        retrieved.append(result)

    return retrieved


# ---------------------------------------------------------------------------
# LLM response generation using Ollama
# ---------------------------------------------------------------------------

def create_rag_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]]
) -> str:
    """
    Build a grounded prompt from retrieved document chunks.

    Each context block receives a source label. The model is asked to cite
    those labels and to say when the documents do not contain the answer.
    """
    context_blocks = []

    for source_number, item in enumerate(retrieved_chunks, start=1):
        source_label = (
            f"[Source {source_number}: {item['source']}, "
            f"page {item['page']}]"
        )

        context_blocks.append(
            f"{source_label}\n{item['text']}"
        )

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are IntelliFlow, a document question-answering assistant.

Answer the user's question using ONLY the document context provided below.

Rules:
1. Do not invent facts or use outside knowledge to fill gaps.
2. If the answer is not present in the context, clearly say:
   "I could not find this information in the uploaded documents."
3. Cite supporting information using the source labels, for example [Source 1].
4. If sources disagree, explain that they appear to disagree.
5. Give a clear, direct answer in simple language.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""
    return prompt.strip()


def generate_answer_with_ollama(
    prompt: str,
    model_name: str,
    temperature: float = 0.1
) -> str:
    """
    Send the RAG prompt to a local Ollama model.

    Ollama must be installed, running, and have the selected model pulled.
    The request is made to Ollama's local HTTP API.
    """
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful assistant. Ground every answer "
                    "in the supplied document context."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    try:
        response = requests.post(
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=180
        )

        # Raise a readable error for HTTP failures (e.g. model not found).
        response.raise_for_status()

        response_data = response.json()
        return response_data["message"]["content"].strip()

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running "
            "and available at http://localhost:11434."
        ) from exc

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The model took too long to respond. Try a smaller Ollama model "
            "or check your system resources."
        ) from exc

    except (requests.exceptions.RequestException, KeyError, ValueError) as exc:
        raise RuntimeError(
            f"Could not generate an answer with Ollama: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Streamlit user interface
# ---------------------------------------------------------------------------

def initialize_session_state() -> None:
    """Create session variables the first time the app is opened."""
    defaults = {
        "chunks": [],
        "faiss_index": None,
        "processed_files": [],
        "chat_history": []
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Document Assistant",
        page_icon="📚",
        layout="wide"
    )

    initialize_session_state()

    st.title("📚 IntelliFlow")
    st.subheader("Ask questions and get answers from your documents")
    st.caption(
        "A Retrieval-Augmented Generation (RAG) application "
        "built with Python, Sentence Transformers, FAISS and Ollama."
    )

    # Sidebar: configuration and document upload.
    with st.sidebar:
        st.header("⚙️ Settings")

        embedding_model_name = st.text_input(
            "Embedding model",
            value=DEFAULT_EMBEDDING_MODEL,
            help="Hugging Face Sentence Transformers model name."
        )

        ollama_model_name = st.text_input(
            "Ollama LLM",
            value=DEFAULT_OLLAMA_MODEL,
            help="The model must already be downloaded in Ollama."
        )

        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=200,
            max_value=3000,
            value=DEFAULT_CHUNK_SIZE,
            step=100
        )

        chunk_overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=1000,
            value=DEFAULT_CHUNK_OVERLAP,
            step=25
        )

        top_k = st.slider(
            "Number of chunks to retrieve",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K
        )

        st.divider()
        st.header("📄 Upload documents")

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )

        process_button = st.button(
            "Process documents",
            type="primary",
            use_container_width=True
        )

        if st.button("Clear processed documents", use_container_width=True):
            st.session_state.chunks = []
            st.session_state.faiss_index = None
            st.session_state.processed_files = []
            st.session_state.chat_history = []
            st.rerun()

    # Process PDFs only when the user clicks the button.
    if process_button:
        if not uploaded_files:
            st.sidebar.warning("Please upload at least one PDF.")
        elif chunk_overlap >= chunk_size:
            st.sidebar.error("Chunk overlap must be smaller than chunk size.")
        else:
            try:
                with st.spinner("Reading and processing your documents..."):
                    pages = extract_pdf_pages(uploaded_files)

                    if not pages:
                        st.error(
                            "No selectable text was found. These PDFs may be "
                            "scanned images and may require OCR."
                        )
                        return

                    chunks = build_document_chunks(
                        pages,
                        chunk_size=int(chunk_size),
                        overlap=int(chunk_overlap)
                    )

                    embedding_model = load_embedding_model(
                        embedding_model_name
                    )

                    index, _ = create_faiss_index(
                        chunks,
                        embedding_model
                    )

                    # Store the processed data for later questions.
                    st.session_state.chunks = chunks
                    st.session_state.faiss_index = index
                    st.session_state.processed_files = [
                        file.name for file in uploaded_files
                    ]
                    st.session_state.chat_history = []

                st.success(
                    f"Processed {len(uploaded_files)} PDF(s) into "
                    f"{len(chunks)} searchable chunks."
                )

            except Exception as exc:
                st.error(f"Document processing failed: {exc}")

    # Main area: document status.
    if st.session_state.faiss_index is not None:
        st.success(
            "Documents are ready. You can now ask questions about them."
        )

        st.write(
            "**Processed files:** "
            + ", ".join(st.session_state.processed_files)
        )

        st.divider()
        st.header("💬 Ask IntelliFlow")

        question = st.text_input(
            "Enter your question",
            placeholder="Example: What are the main findings of this paper?"
        )

        ask_button = st.button("Get answer", type="primary")

        if ask_button:
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    with st.spinner("Searching documents and generating answer..."):
                        embedding_model = load_embedding_model(
                            embedding_model_name
                        )

                        # Step 1: Retrieve the most relevant chunks.
                        retrieved_chunks = retrieve_relevant_chunks(
                            question=question,
                            index=st.session_state.faiss_index,
                            chunks=st.session_state.chunks,
                            embedding_model=embedding_model,
                            top_k=top_k
                        )

                        if not retrieved_chunks:
                            st.warning("No relevant document chunks were found.")
                            return

                        # Step 2: Construct a context-grounded prompt.
                        prompt = create_rag_prompt(
                            question,
                            retrieved_chunks
                        )

                        # Step 3: Generate the answer using Ollama.
                        answer = generate_answer_with_ollama(
                            prompt,
                            model_name=ollama_model_name
                        )

                    st.markdown("### Answer")
                    st.write(answer)

                    # Display retrieved source passages for transparency.
                    st.markdown("### Retrieved sources")

                    for source_number, item in enumerate(
                        retrieved_chunks,
                        start=1
                    ):
                        with st.expander(
                            f"Source {source_number}: {item['source']} "
                            f"(Page {item['page']})"
                        ):
                            st.caption(
                                f"Similarity score: "
                                f"{item['similarity_score']:.4f}"
                            )
                            st.write(item["text"])

                except Exception as exc:
                    st.error(str(exc))

    else:
        st.info(
            "Upload one or more PDFs from the sidebar and click "
            "'Process documents' to get started."
        )

    st.divider()
    st.caption(
        "IntelliFlow is a learning/demo application. "
        "It is not a medical decision-support system."
    )


if __name__ == "__main__":
    main()
