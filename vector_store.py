"""FAISS index creation and similarity-based retrieval."""
from typing import Any
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from embeddings import encode_texts
from settings import DEFAULT_TOP_K


def create_faiss_index(
    chunks: list[dict[str, Any]],
    embedding_model: SentenceTransformer,
) -> tuple[faiss.Index, np.ndarray]:
    """Create an exact inner-product FAISS index from chunk embeddings."""
    chunk_texts = [item["text"] for item in chunks]
    embeddings = encode_texts(chunk_texts, embedding_model)
    vector_dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(vector_dimension)
    index.add(embeddings)
    return index, embeddings


def retrieve_relevant_chunks(
    question: str,
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    embedding_model: SentenceTransformer,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks most similar to the question."""
    question_vector = encode_texts([question], embedding_model)
    number_to_retrieve = min(top_k, index.ntotal)
    if number_to_retrieve <= 0:
        return []

    scores, indices = index.search(question_vector, number_to_retrieve)
    retrieved = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index < 0:
            continue
        result = chunks[int(chunk_index)].copy()
        result["similarity_score"] = float(score)
        retrieved.append(result)
    return retrieved
