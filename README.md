# Local PDF RAG Assistant

A local Retrieval-Augmented Generation (RAG) chatbot. Upload PDF files, index their text in FAISS, and ask questions answered by Qwen 2.5 3B through Ollama.

## Architecture

PDF upload -> PyPDFLoader -> text chunking -> Sentence Transformers embeddings -> FAISS vector store.

Question -> FAISS similarity retrieval (top 4 chunks) -> prompt with retrieved context -> Qwen 2.5 3B via Ollama -> answer with source document and page.

## Requirements

- Windows 10/11
- Python 3.10–3.12
- Ollama installed
- Internet connection for the first Python package and embedding-model downloads
- Sufficient RAM and compatible GPU/CPU for the selected Ollama model

## Setup (Windows CMD)

Open CMD in this project folder.

```bat
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the Ollama model:

```bat
ollama pull qwen2.5:3b
```

Make sure Ollama is running, then test:

```bat
ollama run qwen2.5:3b
```

Start the application:

```bat
streamlit run app.py
```

Streamlit normally opens the app at `http://localhost:8501`.

## How to use

1. Upload one or more text-based PDF files in the sidebar.
2. Click **Process Documents**.
3. Wait for extraction, chunking, embedding generation and FAISS indexing to finish.
4. Ask a question in the chat box.
5. Review the answer and its source document/page references.

## Important notes

- Processing a new upload replaces the previous vector database in `vectorstore/`.
- The embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded on first use and then cached locally.
- Scanned/image-only PDFs may not contain extractable text. OCR is not included in this version.
- FAISS is loaded with `allow_dangerous_deserialization=True` because LangChain's local FAISS persistence uses a pickle metadata file. Only load an index created by this trusted application; never load an untrusted `index.pkl`.
- This version displays chat history during the current Streamlit session. It does not use conversation history to reformulate follow-up questions.
- No paid API key is required. The LLM runs through local Ollama.

## Troubleshooting

### Ollama connection or model error
Check:

```bat
ollama list
ollama run qwen2.5:3b
```

If the model is missing:

```bat
ollama pull qwen2.5:3b
```

If you see a CUDA/PTX error, first update Ollama and the NVIDIA driver as appropriate for your exact GPU. To test CPU-only operation, quit the Ollama tray app, then in one CMD window run:

```bat
set CUDA_VISIBLE_DEVICES=-1
ollama serve
```

Keep that window open and run the Streamlit app from another CMD window. This environment setting applies to the Ollama server started from that window.

### Python package/import error
Activate the virtual environment and reinstall:

```bat
venv\Scripts\activate
pip install -r requirements.txt
```

## Project structure

```text
Local_PDF_RAG_Assistant/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- run.bat
|-- vectorstore/       # created when PDFs are processed
`-- venv/              # created during setup
```
