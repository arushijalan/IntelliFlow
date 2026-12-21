# IntelliFlow — PDF RAG Assistant

IntelliFlow is a local Retrieval-Augmented Generation (RAG) demo. It reads PDF documents, indexes their text, retrieves relevant passages, and asks a local Ollama language model to answer questions using those passages.

## 1. Project structure

```text
IntelliFlow_RAG/
├── app.py
├── requirements.txt
└── README.md
```

## 2. Prerequisites

- Python 3.10 or newer
- Visual Studio Code
- Internet connection for the first-time Python package/model downloads
- Ollama installed and running locally

## 3. Open the project in VS Code

1. Extract the IntelliFlow_RAG folder.
2. Open VS Code.
3. Select **File → Open Folder**.
4. Choose the `IntelliFlow_RAG` folder.
5. Open **Terminal → New Terminal**.

## 4. Create and activate a virtual environment

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

## 5. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Note: `sentence-transformers` installs PyTorch as a dependency in standard installations. On some systems, PyTorch installation may need a hardware-specific command from the official PyTorch installation selector.

## 6. Install and prepare Ollama

Install Ollama from:

https://ollama.com/

Open a terminal and download a model:

```bash
ollama pull llama3.2:3b
```

Make sure Ollama is running. In a separate terminal, you can test it with:

```bash
ollama run llama3.2:3b
```

The app calls Ollama's local API at:

`http://localhost:11434/api/chat`

If you use a different Ollama model, enter its name in the app's sidebar.

## 7. Run IntelliFlow

From the VS Code terminal, inside the project folder:

```bash
streamlit run app.py
```

Streamlit should open the app in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## 8. How to use it

1. Upload one or more text-based PDF files.
2. Click **Process documents**.
3. Wait for extraction, chunking, embedding generation and FAISS indexing.
4. Enter a question about the uploaded documents.
5. Click **Get answer**.
6. Review the answer and expand the retrieved source passages to check the evidence.

## 9. RAG workflow used

```text
PDF files
   |
   v
PyMuPDF text extraction
   |
   v
Overlapping text chunks
   |
   v
Sentence Transformers embeddings
   |
   v
FAISS vector index
   |
   v
Question embedding and similarity search
   |
   v
Retrieved document chunks
   |
   v
Prompt construction
   |
   v
Ollama LLM
   |
   v
Grounded answer + source passages
```

## 10. Important limitations

- This starter app extracts selectable PDF text. Scanned/image-only PDFs need OCR.
- The FAISS index is held in Streamlit session memory; it is rebuilt when documents are processed again.
- The app uses basic character-based chunking and exact FAISS similarity search. More advanced systems may use token-aware/structure-aware chunking, hybrid retrieval and reranking.
- A prompt asking the model to use only the context does not guarantee that hallucinations will never occur. Always inspect the cited source passages.
- Similarity scores are retrieval scores, not proof that a passage is correct.
- Do not upload confidential patient records or identifiable health information to an experimental system without appropriate authorization and safeguards.
- This is an educational prototype, not a clinically validated medical system.

## 11. Interview explanation

You can explain the project like this, provided you have actually run and tested it:

"I built IntelliFlow as a PDF-based RAG application. I used PyMuPDF to extract text, split the text into overlapping chunks, generated embeddings using Sentence Transformers, and stored them in a FAISS index. When a user asks a question, the application embeds the query, retrieves the most similar chunks and passes them as context to a local Ollama model. The answer is displayed along with the retrieved source pages. I designed it to make document-based answers easier to verify."

Only describe it as completed after you have run it and checked its behaviour yourself.
