"""
rag_engine.py
-------------
Core RAG (Retrieval-Augmented Generation) logic for NoteIQ.

Written with modern LangChain LCEL (LangChain Expression Language) — no
deprecated chain classes used.

Interview-ready walkthrough:
  1. PDF Loading     → PyPDFLoader reads and extracts text from every page.
  2. Text Chunking   → RecursiveCharacterTextSplitter breaks text into
                       overlapping chunks so context isn't lost at boundaries.
  3. Embeddings      → HuggingFace sentence-transformers converts each chunk
                       into a dense vector (numerical meaning representation).
  4. FAISS Index     → Vectors are stored in FAISS for fast nearest-neighbour
                       search at query time — no external database required.
  5. Retriever       → User question is embedded; FAISS returns top-k chunks.
  6. LLM (Groq)     → Retrieved chunks + question → grounded prompt → answer.
  7. Summarization   → Map-reduce: summarise each chunk, then combine into one.
"""

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------------------------------------------------------
# Constants — tweak these to trade speed vs. quality
# ---------------------------------------------------------------------------
CHUNK_SIZE    = 1000          # characters per chunk
CHUNK_OVERLAP = 150           # overlap to preserve cross-chunk context
TOP_K_RESULTS = 4             # chunks retrieved per query
EMBED_MODEL   = "all-MiniLM-L6-v2"   # fast, free, local HuggingFace model
GROQ_MODEL    = "llama-3.1-8b-instant"  # Groq-hosted LLaMA 3.1 (replaces decommissioned llama3-8b-8192)


# ---------------------------------------------------------------------------
# Helper — build LLM instance
# ---------------------------------------------------------------------------
def get_llm(api_key: str) -> ChatGroq:
    """Return a ChatGroq LLM configured with the user-supplied key."""
    return ChatGroq(
        api_key=api_key,
        model=GROQ_MODEL,
        temperature=0.2,     # low = more factual, less creative
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# Step 1 + 2 — PDF → pages → overlapping chunks
# ---------------------------------------------------------------------------
def load_and_split_pdf(pdf_path: str) -> list:
    """
    Load a PDF and split into overlapping text chunks.

    Returns list[Document] — each Document has:
      .page_content : raw text of the chunk
      .metadata     : {"source": filename, "page": page_number}
    """
    loader = PyPDFLoader(pdf_path)
    pages  = loader.load()                          # one Document per page

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],    # tries splits in order
    )
    chunks = splitter.split_documents(pages)
    return chunks


# ---------------------------------------------------------------------------
# Step 3 + 4 — chunks → embeddings → FAISS vector store
# ---------------------------------------------------------------------------
def build_vector_store(chunks: list) -> FAISS:
    """
    Embed chunks with a local HuggingFace model and index them in FAISS.

    The model is downloaded once and cached in ~/.cache/huggingface/
    FAISS stores vectors in RAM — no disk/DB setup needed.
    """
    embeddings   = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


# ---------------------------------------------------------------------------
# Step 5 + 6 — RAG: question → retrieve → LLM → grounded answer
# ---------------------------------------------------------------------------
def answer_question(vector_store: FAISS, question: str, api_key: str) -> str:
    """
    Retrieval-Augmented Generation pipeline (pure LCEL):

        question
          ↓
        embed question → FAISS nearest-neighbour search → top-k chunks
          ↓
        grounded prompt (chunks + question) → Groq LLaMA 3 → answer
    """
    # 1. Retrieve most relevant chunks
    retriever    = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )
    relevant_docs = retriever.invoke(question)
    context       = "\n\n".join(doc.page_content for doc in relevant_docs)

    # 2. Build a grounded prompt — LLM must answer from context only
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a helpful study assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I couldn't find this in the uploaded notes."

Context:
{context}

Question: {question}

Answer:""",
    )

    # 3. LCEL chain: prompt | LLM | parse to string
    llm    = get_llm(api_key)
    chain  = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer


# ---------------------------------------------------------------------------
# Step 7 — Summarization via map-reduce (pure LCEL, no deprecated chains)
# ---------------------------------------------------------------------------
def summarize_pdf(chunks: list, api_key: str) -> str:
    """
    Two-stage map-reduce summarization using LCEL:

      MAP    — group chunks into batches of 5, summarise each batch.
               Batching reduces API calls (50 chunks → 10 calls instead of 50)
               and prevents Groq rate-limit errors.
      REDUCE — combine all batch summaries into one final coherent summary.

    Why map-reduce?
      LLaMA 3 8B has an 8192-token limit — a full PDF won't fit in one call.
      Map-reduce processes it in pieces, then merges the results.
    """
    llm    = get_llm(api_key)
    parser = StrOutputParser()

    # MAP prompt — summarise a batch of chunks
    map_prompt = PromptTemplate(
        input_variables=["text"],
        template="""Summarise the key concepts from the following study notes.
Be concise. Focus on definitions, facts, and important ideas.

Text:
{text}

Summary:""",
    )

    # REDUCE prompt — merge all batch summaries into one
    reduce_prompt = PromptTemplate(
        input_variables=["text"],
        template="""You are given partial summaries of a study document.
Combine them into a single, well-structured final summary.
Use bullet points for each key concept. Be clear and concise.

Partial summaries:
{text}

Final Summary:""",
    )

    # MAP stage — merge every 5 chunks into one batch to reduce API calls
    BATCH_SIZE = 5
    batches = [chunks[i : i + BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]

    map_chain = map_prompt | llm | parser
    batch_summaries = []

    for batch in batches:
        batch_text = "\n\n".join(c.page_content for c in batch)
        try:
            summary = map_chain.invoke({"text": batch_text})
            batch_summaries.append(summary)
        except Exception as e:
            batch_summaries.append(f"[Skipped: {str(e)[:60]}]")

    # REDUCE stage — truncate if combined text is too long for context window
    combined = "\n\n---\n\n".join(batch_summaries)
    if len(combined) > 12000:
        combined = combined[:12000] + "\n\n[...truncated...]"

    reduce_chain = reduce_prompt | llm | parser
    final = reduce_chain.invoke({"text": combined})
    return final
