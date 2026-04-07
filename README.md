# 🧠 NoteIQ — AI-Powered Notes Assistant

> LangChain · FAISS · Groq (LLaMA 3) · Streamlit · uv

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Set your Groq API key
cp .env.example .env
# Edit .env and paste your key from https://console.groq.com

# 3. Run the app
uv run streamlit run app.py
```

## System Workflow

```
Summarization:  PDF → Load → Chunk → map-reduce LLM Chain → Summary
RAG Q&A:        PDF → Chunk → Embeddings → FAISS → Retrieve Top-K → LLM → Answer
```

## Tech Stack

| Layer        | Tool                          |
|------------- |-------------------------------|
| UI           | Streamlit                     |
| Framework    | LangChain (LCEL)              |
| LLM          | Groq — `llama3-8b-8192`       |
| Embeddings   | HuggingFace `all-MiniLM-L6-v2`|
| Vector DB    | FAISS (in-memory)             |
| PDF Parser   | PyPDF                         |
| Package Mgr  | uv                            |

## Interview Explanation

1. **PDF Loading** — `PyPDFLoader` reads each page as a `Document`.
2. **Chunking** — `RecursiveCharacterTextSplitter` breaks text into 1 000-char chunks with 150-char overlap so context isn't lost at boundaries.
3. **Embeddings** — Each chunk is converted to a dense vector by a local HuggingFace model.
4. **FAISS Indexing** — Vectors are stored in FAISS for O(log n) nearest-neighbour search — no external DB needed.
5. **RAG Retrieval** — The user's question is embedded, matched against FAISS, and the top-4 chunks are returned.
6. **LLM Generation** — Retrieved chunks + question are sent to Groq's hosted LLaMA 3 via a grounded prompt.
7. **Summarization** — A map-reduce chain summarises each chunk independently, then combines into a final summary (handles large PDFs).
