"""Sentence Transformer loading and embedding generation."""
import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and cache the embedding model across Streamlit reruns."""
    return SentenceTransformer(model_name)


def encode_texts(texts: list[str], embedding_model: SentenceTransformer) -> np.ndarray:
    """Encode text and return normalized float32 vectors."""
    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
