# 🧠 NoteIQ — AI-Powered Notes Assistant

> Upload PDF notes → Get instant summaries & ask questions using **LangChain + RAG + Groq**

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR-USERNAME/NoteIQ.git
cd NoteIQ

# 2. Install all dependencies (uses uv)
uv sync

# 3. Set your Groq API key
cp .env.example .env
# Edit .env → paste your key from https://console.groq.com

# 4. Run the app
uv run streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🛠️ Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| Framework | LangChain (LCEL) |
| LLM | Groq — `llama3-8b-8192` |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` (ONNX, no PyTorch) |
| Vector DB | FAISS (in-memory) |
| PDF Parser | PyPDF |
| Package Manager | `uv` |

---

## ⚙️ System Workflow

```
Summarization:  PDF → Load → Chunk → Map-Reduce LLM Chain → Summary
RAG Q&A:        PDF → Chunk → Embed → FAISS → Retrieve Top-K → LLM → Answer
```

---

## 📁 Project Structure

```
NoteIQ/
├── app.py           ← Streamlit UI (tabs, chat, upload, stats)
├── rag_engine.py    ← Core RAG logic (PDF → FAISS → Groq)
├── pyproject.toml   ← uv dependencies
├── .env.example     ← API key template
├── .gitignore       ← Excludes .env, .venv, __pycache__
└── README.md        ← This file
```

---

## 🔑 Getting a Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up / log in
3. Navigate to **API Keys** → **Create API Key**
4. Copy and paste it into your `.env` file

---

## 💡 Features

- 📄 **Upload any PDF** — lecture notes, textbooks, research papers
- 📝 **AI Summary** — map-reduce summarization handles large documents
- 💬 **RAG Q&A** — grounded answers from your document, no hallucinations
- ⚡ **Fast** — ONNX embeddings (no PyTorch), Groq LPU inference
- 🎨 **Interactive UI** — tabs, progress tracker, chat bubbles, export buttons
