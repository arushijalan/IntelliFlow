"""Streamlit user interface for IntelliFlow."""
import streamlit as st

from settings import (
    APP_NAME,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_TOP_K,
)
from document_processor import extract_pdf_pages, build_document_chunks
from embeddings import load_embedding_model
from vector_store import create_faiss_index, retrieve_relevant_chunks
from rag_pipeline import create_rag_prompt
from ollama_service import generate_answer_with_ollama


def initialize_session_state() -> None:
    """Create session variables the first time the app is opened."""
    defaults = {
        "chunks": [],
        "faiss_index": None,
        "processed_files": [],
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar():
    """Render settings and document upload controls."""
    with st.sidebar:
        st.header("⚙️ Settings")
        embedding_model_name = st.text_input(
            "Embedding model",
            value=DEFAULT_EMBEDDING_MODEL,
            help="Hugging Face Sentence Transformers model name.",
        )
        ollama_model_name = st.text_input(
            "Ollama LLM",
            value=DEFAULT_OLLAMA_MODEL,
            help="The model must already be downloaded in Ollama.",
        )
        chunk_size = st.number_input(
            "Chunk size (characters)", min_value=200, max_value=3000,
            value=DEFAULT_CHUNK_SIZE, step=100,
        )
        chunk_overlap = st.number_input(
            "Chunk overlap (characters)", min_value=0, max_value=1000,
            value=DEFAULT_CHUNK_OVERLAP, step=25,
        )
        top_k = st.slider(
            "Number of chunks to retrieve", min_value=1, max_value=10,
            value=DEFAULT_TOP_K,
        )
        st.divider()
        st.header("📄 Upload documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files", type=["pdf"], accept_multiple_files=True,
        )
        process_button = st.button(
            "Process documents", type="primary", use_container_width=True,
        )
        clear_button = st.button(
            "Clear processed documents", use_container_width=True,
        )

    if clear_button:
        st.session_state.chunks = []
        st.session_state.faiss_index = None
        st.session_state.processed_files = []
        st.session_state.chat_history = []
        st.rerun()

    return (
        embedding_model_name,
        ollama_model_name,
        int(chunk_size),
        int(chunk_overlap),
        int(top_k),
        uploaded_files,
        process_button,
    )


def process_uploaded_documents(
    uploaded_files,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model_name: str,
) -> None:
    """Extract, chunk, embed and index the uploaded PDF documents."""
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
        return
    if chunk_overlap >= chunk_size:
        st.sidebar.error("Chunk overlap must be smaller than chunk size.")
        return

    try:
        with st.spinner("Reading and processing your documents..."):
            pages = extract_pdf_pages(uploaded_files)
            if not pages:
                st.error(
                    "No selectable text was found. These PDFs may be scanned "
                    "images and may require OCR."
                )
                return

            chunks = build_document_chunks(
                pages, chunk_size=chunk_size, overlap=chunk_overlap,
            )
            if not chunks:
                st.error("No text chunks could be created from these PDFs.")
                return

            embedding_model = load_embedding_model(embedding_model_name)
            index, _ = create_faiss_index(chunks, embedding_model)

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


def render_question_answering(
    embedding_model_name: str,
    ollama_model_name: str,
    top_k: int,
) -> None:
    """Render the question box, generate answers and show retrieved sources."""
    st.success("Documents are ready. You can now ask questions about them.")
    st.write("**Processed files:** " + ", ".join(st.session_state.processed_files))
    st.divider()
    st.header("💬 Ask IntelliFlow")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What are the main findings of this paper?",
    )
    ask_button = st.button("Get answer", type="primary")

    if ask_button:
        if not question.strip():
            st.warning("Please enter a question.")
            return

        try:
            with st.spinner("Searching documents and generating answer..."):
                embedding_model = load_embedding_model(embedding_model_name)
                retrieved_chunks = retrieve_relevant_chunks(
                    question=question,
                    index=st.session_state.faiss_index,
                    chunks=st.session_state.chunks,
                    embedding_model=embedding_model,
                    top_k=top_k,
                )
                if not retrieved_chunks:
                    st.warning("No relevant document chunks were found.")
                    return

                prompt = create_rag_prompt(question, retrieved_chunks)
                answer = generate_answer_with_ollama(
                    prompt, model_name=ollama_model_name,
                )

            st.markdown("### Answer")
            st.write(answer)
            st.markdown("### Retrieved sources")

            for source_number, item in enumerate(retrieved_chunks, start=1):
                with st.expander(
                    f"Source {source_number}: {item['source']} "
                    f"(Page {item['page']})"
                ):
                    st.caption(
                        f"Similarity score: {item['similarity_score']:.4f}"
                    )
                    st.write(item["text"])
        except Exception as exc:
            st.error(str(exc))


def run_app() -> None:
    """Configure and render the full Streamlit application."""
    st.set_page_config(
        page_title=f"{APP_NAME} | Document Assistant",
        page_icon="📚",
        layout="wide",
    )
    initialize_session_state()

    st.title("📚 IntelliFlow")
    st.subheader("Ask questions and get answers from your documents")
    st.caption(
        "A Retrieval-Augmented Generation (RAG) application built with "
        "Python, Sentence Transformers, FAISS and Ollama."
    )

    (
        embedding_model_name,
        ollama_model_name,
        chunk_size,
        chunk_overlap,
        top_k,
        uploaded_files,
        process_button,
    ) = render_sidebar()

    if process_button:
        process_uploaded_documents(
            uploaded_files,
            chunk_size,
            chunk_overlap,
            embedding_model_name,
        )

    if st.session_state.faiss_index is not None:
        render_question_answering(
            embedding_model_name, ollama_model_name, top_k,
        )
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
