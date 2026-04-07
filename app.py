"""
app.py
------
NoteIQ — AI-Powered Notes Assistant
Enhanced interactive Streamlit frontend.

Run with:
    uv run streamlit run app.py
"""

import os
import tempfile
import time

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    answer_question,
    build_vector_store,
    load_and_split_pdf,
    summarize_pdf,
)

load_dotenv()

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NoteIQ — AI Notes Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main .block-container { padding-top: 1rem; max-width: 1100px; }

/* ── Animated gradient hero ── */
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.hero {
    background: linear-gradient(-45deg, #667eea, #764ba2, #f093fb, #4facfe);
    background-size: 400% 400%;
    animation: gradientShift 8s ease infinite;
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    color: white;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 60%);
    animation: pulse 4s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50%       { transform: scale(1.1); opacity: 1; }
}
.hero h1  { font-size: 2.6rem; font-weight: 800; margin: 0; letter-spacing: -1px; }
.hero p   { font-size: 1.05rem; opacity: 0.9; margin: 0.5rem 0 0; font-weight: 300; }
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.2);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 30px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 1rem;
    letter-spacing: 1px;
}

/* ── Stat cards ── */
.stats-row { display: flex; gap: 1rem; margin: 1.2rem 0; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 120px;
    background: linear-gradient(135deg, #1e1e2e, #313244);
    border: 1px solid #45475a;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.stat-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(0,0,0,0.3);
}
.stat-card .num  { font-size: 1.8rem; font-weight: 700; color: #cba6f7; }
.stat-card .lbl  { font-size: 0.75rem; color: #a6adc8; margin-top: 2px; font-weight: 500; }

/* ── Step pipeline ── */
.pipeline {
    display: flex; gap: 0; align-items: center;
    margin: 1.5rem 0; overflow-x: auto; padding-bottom: 4px;
}
.step {
    display: flex; flex-direction: column; align-items: center;
    min-width: 90px;
}
.step-circle {
    width: 44px; height: 44px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem; font-weight: 700;
    background: #313244; border: 2px solid #45475a;
    transition: all 0.3s;
}
.step-circle.active  { background: linear-gradient(135deg,#cba6f7,#89b4fa); border-color: #cba6f7; color: #1e1e2e; }
.step-circle.done    { background: #a6e3a1; border-color: #a6e3a1; color: #1e1e2e; }
.step-label { font-size: 0.68rem; color: #a6adc8; margin-top: 6px; text-align: center; font-weight: 500; }
.step-arrow { flex: 1; height: 2px; background: #45475a; min-width: 20px; margin-bottom: 20px; }
.step-arrow.done { background: #a6e3a1; }

/* ── Upload zone ── */
.upload-zone {
    border: 2px dashed #45475a;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    background: rgba(49,50,68,0.3);
    transition: border-color 0.3s, background 0.3s;
    cursor: pointer;
}
.upload-zone:hover { border-color: #cba6f7; background: rgba(203,166,247,0.05); }
.upload-icon { font-size: 3rem; margin-bottom: 0.5rem; }

/* ── Chat bubbles ── */
@keyframes slideUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
.bubble-user {
    background: linear-gradient(135deg, #4facfe, #00f2fe);
    color: #1e1e2e;
    border-radius: 18px 18px 4px 18px;
    padding: 0.85rem 1.2rem;
    margin: 0.6rem 0 0.6rem auto;
    max-width: 75%;
    font-weight: 500;
    animation: slideUp 0.3s ease;
    width: fit-content;
    margin-left: auto;
}
.bubble-ai {
    background: #313244;
    border: 1px solid #45475a;
    border-left: 4px solid #cba6f7;
    color: #cdd6f4;
    border-radius: 4px 18px 18px 18px;
    padding: 0.85rem 1.2rem;
    margin: 0.6rem 0;
    max-width: 85%;
    line-height: 1.7;
    animation: slideUp 0.3s ease;
}
.bubble-meta {
    font-size: 0.7rem; color: #6c7086; margin-top: 0.3rem; padding: 0 0.3rem;
}

/* ── Summary box ── */
.summary-box {
    background: #1e1e2e;
    border: 1px solid #45475a;
    border-left: 5px solid #a6e3a1;
    border-radius: 12px;
    padding: 1.5rem;
    color: #cdd6f4;
    line-height: 1.8;
    animation: slideUp 0.4s ease;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #1e1e2e;
    border-right: 1px solid #313244;
}
.sidebar-logo {
    text-align: center;
    padding: 1rem 0 0.5rem;
    font-size: 2.5rem;
}
.status-dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; margin-right: 6px;
    background: #45475a;
}
.status-dot.green  { background: #a6e3a1; box-shadow: 0 0 6px #a6e3a1; }
.status-dot.yellow { background: #f9e2af; box-shadow: 0 0 6px #f9e2af; }
.status-dot.red    { background: #f38ba8; box-shadow: 0 0 6px #f38ba8; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #1e1e2e;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid #313244;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #a6adc8;
    font-weight: 500;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #cba6f7, #89b4fa) !important;
    color: #1e1e2e !important;
    font-weight: 600 !important;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px; font-weight: 600;
    transition: all 0.2s ease;
    border: 1px solid #45475a;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,0,0,0.3);
}

/* ── Misc ── */
.tip-box {
    background: rgba(137,180,250,0.1);
    border: 1px solid rgba(137,180,250,0.3);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.85rem;
    color: #89b4fa;
    margin: 0.8rem 0;
}
.divider-text {
    text-align: center; color: #45475a;
    font-size: 0.8rem; margin: 1rem 0;
    position: relative;
}
</style>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
for key, default in {
    "vector_store": None,
    "chunks": [],
    "summary": "",
    "chat_history": [],
    "pdf_name": "",
    "pdf_pages": 0,
    "pdf_chars": 0,
    "indexing_done": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🧠</div>', unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center;margin:0;font-size:1.3rem;font-weight:700;'>NoteIQ</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#6c7086;font-size:0.8rem;margin-top:4px;'>AI-Powered Notes Assistant</p>", unsafe_allow_html=True)
    st.divider()

    # API Key
    st.markdown("**⚙️ Configuration**")
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        placeholder="gsk_...",
        help="Free key at console.groq.com",
    )

    st.divider()

    # System status
    st.markdown("**📡 System Status**")
    api_ok  = bool(groq_api_key)
    pdf_ok  = st.session_state.indexing_done
    chat_ok = len(st.session_state.chat_history) > 0

    st.markdown(
        f"<p style='font-size:0.85rem;margin:4px 0;'>"
        f"<span class='status-dot {'green' if api_ok else 'red'}'></span>"
        f"{'API Key Connected' if api_ok else 'API Key Missing'}</p>"
        f"<p style='font-size:0.85rem;margin:4px 0;'>"
        f"<span class='status-dot {'green' if pdf_ok else 'yellow'}'></span>"
        f"{'PDF Indexed' if pdf_ok else 'No PDF Loaded'}</p>"
        f"<p style='font-size:0.85rem;margin:4px 0;'>"
        f"<span class='status-dot {'green' if chat_ok else 'yellow'}'></span>"
        f"{'Chat Active ({} msgs)'.format(len(st.session_state.chat_history)) if chat_ok else 'No Questions Yet'}</p>",
        unsafe_allow_html=True,
    )

    st.divider()

    # Pipeline visual
    st.markdown("**🏗️ RAG Pipeline**")
    steps = [("📄", "Load"), ("✂️", "Chunk"), ("🔢", "Embed"), ("🗄️", "FAISS"), ("🔍", "Retrieve"), ("🤖", "LLM")]
    html = "<div style='display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;'>"
    for icon, label in steps:
        html += f"<div style='background:#313244;border:1px solid #45475a;border-radius:8px;padding:5px 8px;font-size:0.72rem;color:#cdd6f4;text-align:center;min-width:52px;'>{icon}<br/><b>{label}</b></div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    st.divider()
    st.markdown("<p style='font-size:0.72rem;color:#45475a;text-align:center;'>LLM: llama3-8b-8192 · Embeddings: BAAI/bge-small-en-v1.5 · Vector DB: FAISS</p>", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">✨ POWERED BY GROQ + LANGCHAIN</div>
    <h1>🧠 NoteIQ</h1>
    <p>Upload your PDF notes — get instant summaries &amp; ask questions using Retrieval-Augmented Generation</p>
</div>
""", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_summary, tab_chat = st.tabs(["📄  Upload & Index", "📝  Summarize", "💬  Ask Questions"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD
# ════════════════════════════════════════════════════════════════════════════════
with tab_upload:

    st.markdown("### Upload your PDF notes")
    st.markdown("<div class='tip-box'>💡 <b>Tip:</b> Any PDF works — lecture notes, textbooks, research papers, reports.</div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Drop your PDF here", type=["pdf"], label_visibility="collapsed")

    if uploaded_file:
        is_new = uploaded_file.name != st.session_state.pdf_name

        if is_new:
            # Reset state for new file
            st.session_state.update({
                "pdf_name": uploaded_file.name,
                "summary": "",
                "chat_history": [],
                "vector_store": None,
                "indexing_done": False,
            })

            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Step-by-step progress
            progress_bar = st.progress(0, text="Starting…")
            status_area  = st.empty()

            status_area.info("📖 Step 1/3 — Loading PDF pages…")
            progress_bar.progress(10, text="Loading PDF…")
            time.sleep(0.3)

            chunks = load_and_split_pdf(tmp_path)
            progress_bar.progress(40, text="Chunking text…")
            status_area.info(f"✂️ Step 2/3 — Split into **{len(chunks)}** chunks…")
            time.sleep(0.3)

            status_area.info("🔢 Step 3/3 — Building FAISS vector index…")
            progress_bar.progress(70, text="Building vector index…")
            vector_store = build_vector_store(chunks)
            progress_bar.progress(100, text="Done!")
            time.sleep(0.3)

            st.session_state.chunks      = chunks
            st.session_state.vector_store= vector_store
            st.session_state.pdf_pages   = chunks[-1].metadata.get("page", len(chunks)) + 1 if chunks else 0
            st.session_state.pdf_chars   = sum(len(c.page_content) for c in chunks)
            st.session_state.indexing_done = True

            os.unlink(tmp_path)
            progress_bar.empty()
            status_area.empty()
            st.balloons()

        # ── Stats ──
        st.success(f"✅ **{st.session_state.pdf_name}** indexed and ready!")
        st.markdown(f"""
        <div class="stats-row">
            <div class="stat-card">
                <div class="num">{st.session_state.pdf_pages}</div>
                <div class="lbl">📄 PAGES</div>
            </div>
            <div class="stat-card">
                <div class="num">{len(st.session_state.chunks)}</div>
                <div class="lbl">✂️ CHUNKS</div>
            </div>
            <div class="stat-card">
                <div class="num">{st.session_state.pdf_chars // 1000}K</div>
                <div class="lbl">🔤 CHARS</div>
            </div>
            <div class="stat-card">
                <div class="num">384</div>
                <div class="lbl">🔢 VECTOR DIM</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Pipeline progress tracker
        st.markdown("**Pipeline Status:**")
        st.markdown("""
        <div class="pipeline">
            <div class="step">
                <div class="step-circle done">📄</div>
                <div class="step-label">PDF<br/>Loaded</div>
            </div>
            <div class="step-arrow done"></div>
            <div class="step">
                <div class="step-circle done">✂️</div>
                <div class="step-label">Text<br/>Chunked</div>
            </div>
            <div class="step-arrow done"></div>
            <div class="step">
                <div class="step-circle done">🔢</div>
                <div class="step-label">Embedded<br/>(ONNX)</div>
            </div>
            <div class="step-arrow done"></div>
            <div class="step">
                <div class="step-circle done">🗄️</div>
                <div class="step-label">FAISS<br/>Indexed</div>
            </div>
            <div class="step-arrow"></div>
            <div class="step">
                <div class="step-circle active">⏳</div>
                <div class="step-label">Ready<br/>to Query</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='tip-box'>👇 <b>Next step:</b> Head to the <b>Summarize</b> tab to generate a summary, or <b>Ask Questions</b> to chat with your notes.</div>", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="upload-zone">
            <div class="upload-icon">📂</div>
            <p style="color:#cdd6f4;font-weight:600;margin:0;">Click above to upload a PDF</p>
            <p style="color:#6c7086;font-size:0.85rem;margin:4px 0 0;">Supports any PDF — lecture notes, books, papers</p>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — SUMMARIZE
# ════════════════════════════════════════════════════════════════════════════════
with tab_summary:

    st.markdown("### 📝 AI-Generated Summary")

    if not st.session_state.indexing_done:
        st.markdown("<div class='tip-box'>👈 Upload a PDF in the <b>Upload & Index</b> tab first.</div>", unsafe_allow_html=True)
    else:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(f"**Document:** `{st.session_state.pdf_name}`")
        with col2:
            generate_btn = st.button("⚡ Generate Summary", type="primary", use_container_width=True)

        if generate_btn:
            if not groq_api_key:
                st.warning("⚠️ Enter your Groq API key in the sidebar.")
            else:
                with st.status("🤖 Running map-reduce summarization…", expanded=True) as status:
                    st.write(f"📦 Processing **{len(st.session_state.chunks)}** chunks…")
                    st.write("🗺️ MAP: Summarizing each chunk individually…")
                    summary = summarize_pdf(st.session_state.chunks, groq_api_key)
                    st.write("⚗️ REDUCE: Combining into final summary…")
                    st.session_state.summary = summary
                    status.update(label="✅ Summary ready!", state="complete")

        if st.session_state.summary:
            st.markdown("---")
            st.markdown("#### 📋 Summary")
            st.markdown(f'<div class="summary-box">{st.session_state.summary}</div>', unsafe_allow_html=True)

            # Copy / download
            st.download_button(
                "⬇️ Download Summary",
                data=st.session_state.summary,
                file_name=f"{st.session_state.pdf_name}_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — CHAT / Q&A
# ════════════════════════════════════════════════════════════════════════════════
with tab_chat:

    st.markdown("### 💬 Ask Questions About Your Notes")

    if not st.session_state.indexing_done:
        st.markdown("<div class='tip-box'>👈 Upload a PDF in the <b>Upload & Index</b> tab first.</div>", unsafe_allow_html=True)
    else:
        # Suggested questions
        if not st.session_state.chat_history:
            st.markdown("**💡 Try asking:**")
            suggestions = [
                "What are the main topics covered?",
                "Summarize the key concepts",
                "What are the important definitions?",
                "Explain the main idea in simple terms",
            ]
            cols = st.columns(2)
            for i, s in enumerate(suggestions):
                if cols[i % 2].button(f"❓ {s}", use_container_width=True, key=f"sug_{i}"):
                    if not groq_api_key:
                        st.warning("⚠️ Enter your Groq API key in the sidebar.")
                    else:
                        with st.spinner("🔍 Retrieving & generating…"):
                            ans = answer_question(st.session_state.vector_store, s, groq_api_key)
                        st.session_state.chat_history.append({"q": s, "a": ans, "t": time.strftime("%H:%M")})
                        st.rerun()

        # Chat history
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.chat_history:
                st.markdown(f'<div class="bubble-user">{msg["q"]}</div><div class="bubble-meta" style="text-align:right;">You · {msg.get("t","")}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="bubble-ai">{msg["a"]}</div><div class="bubble-meta">🤖 NoteIQ · {msg.get("t","")}</div>', unsafe_allow_html=True)
                st.markdown("<hr style='border-color:#313244;margin:0.5rem 0;'/>", unsafe_allow_html=True)

        # Input
        st.markdown("---")
        col_q, col_send = st.columns([5, 1])
        with col_q:
            user_input = st.text_input(
                "Ask anything…",
                placeholder="e.g. What is the main concept of Chapter 2?",
                label_visibility="collapsed",
                key="chat_input",
            )
        with col_send:
            send_btn = st.button("Send 🚀", use_container_width=True, type="primary")

        if send_btn and user_input.strip():
            if not groq_api_key:
                st.warning("⚠️ Enter your Groq API key in the sidebar.")
            else:
                with st.spinner("🔍 Searching notes & generating answer…"):
                    ans = answer_question(st.session_state.vector_store, user_input, groq_api_key)
                st.session_state.chat_history.append({"q": user_input, "a": ans, "t": time.strftime("%H:%M")})
                st.rerun()

        # Chat controls
        if st.session_state.chat_history:
            col_a, col_b = st.columns(2)
            with col_a:
                chat_text = "\n\n".join([f"Q: {m['q']}\nA: {m['a']}" for m in st.session_state.chat_history])
                st.download_button("⬇️ Export Chat", data=chat_text,
                                   file_name="noteiq_chat.txt", mime="text/plain",
                                   use_container_width=True)
            with col_b:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    st.session_state.chat_history = []
                    st.rerun()

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:2rem 0 1rem;color:#45475a;font-size:0.82rem;'>
    🧠 <b>NoteIQ</b> &nbsp;·&nbsp; Built with LangChain · FAISS · Groq · Streamlit · uv
    &nbsp;·&nbsp; <span style='color:#cba6f7;'>RAG-powered</span>
</div>
""", unsafe_allow_html=True)
