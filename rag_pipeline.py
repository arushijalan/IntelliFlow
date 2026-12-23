"""RAG prompt construction."""
from typing import Any


def create_rag_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """Build a document-grounded prompt with source labels."""
    context_blocks = []
    for source_number, item in enumerate(retrieved_chunks, start=1):
        source_label = (
            f"[Source {source_number}: {item['source']}, "
            f"page {item['page']}]"
        )
        context_blocks.append(f"{source_label}\n{item['text']}")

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
