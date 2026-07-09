"""
app.py - Streamlit Chat UI for HR Policy RAG Chatbot
====================================================
Features:
  - Modern glassmorphism-inspired dark-themed chat UI
  - Sidebar with department filter (Auto / Leave / IT / Benefits / General)
  - Google API key status indicator
  - Ingestion trigger button
  - Clear chat control
  - Expandable "Sources" panel below each AI response
  - Streaming-friendly response display
"""

import os
import subprocess
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

# ---------------------------------------------------------------------------
# Page config (must be the very first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HR Policy Assistant | Acme Corp",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Dark glassmorphism theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ---- Google Font ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ---- Global Reset ---- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* ---- App Background ---- */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ---- Main container ---- */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 900px;
}

/* ---- Header ---- */
.hr-header {
    text-align: center;
    padding: 1.5rem 1rem 1rem;
    margin-bottom: 1.5rem;
}
.hr-header h1 {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}
.hr-header p {
    color: rgba(255,255,255,0.55);
    font-size: 0.95rem;
}

/* ---- Chat messages ---- */
.stChatMessage {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(10px);
    margin-bottom: 0.8rem !important;
    padding: 0.8rem 1rem !important;
}

/* User messages */
[data-testid="chat-message-user"] {
    background: rgba(167, 139, 250, 0.1) !important;
    border-color: rgba(167, 139, 250, 0.2) !important;
}

/* Assistant messages */
[data-testid="chat-message-assistant"] {
    background: rgba(96, 165, 250, 0.06) !important;
    border-color: rgba(96, 165, 250, 0.15) !important;
}

.stChatMessage p, .stChatMessage li, .stChatMessage span {
    color: rgba(255, 255, 255, 0.88) !important;
}

/* ---- Chat input ---- */
.stChatInput > div {
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(10px);
}
.stChatInput textarea {
    color: rgba(255, 255, 255, 0.9) !important;
    background: transparent !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    backdrop-filter: blur(10px);
}
section[data-testid="stSidebar"] * {
    color: rgba(255, 255, 255, 0.85) !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stMarkdown p {
    color: rgba(255, 255, 255, 0.65) !important;
    font-size: 0.85rem;
}

/* ---- Selectbox ---- */
.stSelectbox > div > div {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 10px !important;
    color: rgba(255,255,255,0.9) !important;
}

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #4338ca) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
}

/* ---- Expander (Sources) ---- */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: rgba(255,255,255,0.7) !important;
    font-size: 0.82rem !important;
}
.streamlit-expanderContent {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 0 0 10px 10px !important;
}

/* ---- Source cards ---- */
.source-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}
.source-card .source-meta {
    font-size: 0.75rem;
    color: rgba(167, 139, 250, 0.85);
    font-weight: 600;
    margin-bottom: 0.35rem;
    letter-spacing: 0.3px;
}
.source-card .source-snippet {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.6);
    line-height: 1.5;
    font-style: italic;
}

/* ---- Status badges ---- */
.badge-active {
    display: inline-block;
    background: rgba(52, 211, 153, 0.15);
    color: #34d399;
    border: 1px solid rgba(52, 211, 153, 0.3);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 500;
}
.badge-inactive {
    display: inline-block;
    background: rgba(248, 113, 113, 0.12);
    color: #f87171;
    border: 1px solid rgba(248, 113, 113, 0.3);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 500;
}
.badge-filter {
    display: inline-block;
    background: rgba(96, 165, 250, 0.12);
    color: #60a5fa;
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 500;
    margin-left: 6px;
}

/* ---- Divider ---- */
hr {
    border-color: rgba(255,255,255,0.08) !important;
}

/* ---- Info / Warning boxes ---- */
.stAlert {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 10px !important;
}

/* ---- Dept tag chips ---- */
.dept-chip-leave   { color: #86efac; }
.dept-chip-it      { color: #93c5fd; }
.dept-chip-benefits { color: #fcd34d; }
.dept-chip-general { color: #c4b5fd; }
.dept-chip-all     { color: #94a3b8; }

/* ---- Spinner ---- */
.stSpinner > div {
    border-top-color: #7c3aed !important;
}

/* ---- File uploader ---- */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1.5px dashed rgba(167,139,250,0.35) !important;
    border-radius: 12px !important;
    padding: 0.5rem !important;
}
[data-testid="stFileUploader"] label {
    color: rgba(255,255,255,0.7) !important;
    font-size: 0.82rem !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
}

/* ---- Uploaded file pills ---- */
.upload-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(52,211,153,0.08);
    border: 1px solid rgba(52,211,153,0.2);
    border-radius: 8px;
    padding: 5px 10px;
    margin-bottom: 5px;
    font-size: 0.78rem;
    color: rgba(255,255,255,0.75);
}
.upload-pill .pill-icon { color: #34d399; font-size: 0.9rem; }
.upload-pill .pill-name { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.upload-pill .pill-size { color: rgba(255,255,255,0.35); font-size: 0.7rem; }

/* Scrollbar styling */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
::-webkit-scrollbar-thumb { background: rgba(167,139,250,0.3); border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": ..., "content": ...}
if "source_map" not in st.session_state:
    st.session_state.source_map = {}  # message_index → list of source dicts
if "db_ready" not in st.session_state:
    st.session_state.db_ready = Path("chroma_db").exists()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 1rem 0 0.5rem;'>
            <div style='font-size:2.5rem;'>🏢</div>
            <div style='font-weight:700; font-size:1.05rem; color:rgba(255,255,255,0.9);'>
                HR Policy Assistant
            </div>
            <div style='font-size:0.75rem; color:rgba(255,255,255,0.4); margin-top:2px;'>
                Powered by Gemini
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # --- API Key Status ---
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if api_key:
        st.markdown(
            "<div>API Key <span class='badge-active'>✓ Connected</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div>API Key <span class='badge-inactive'>✗ Missing</span></div>",
            unsafe_allow_html=True,
        )
        st.caption("Add GOOGLE_API_KEY to your .env file.")

    # Test connection button
    if api_key:
        if st.button("🔌 Test API Connection", use_container_width=True):
            with st.spinner("Testing Gemini connection..."):
                try:
                    from chain import test_api_connection
                    ok, msg = test_api_connection()
                    if ok:
                        st.success(f"✅ {msg}")
                    else:
                        st.error(f"❌ {msg}")
                        if "500" in msg or "transient" in msg.lower():
                            st.caption("💡 This is a temporary Google server error. Wait a moment and try again.")
                        elif "invalid api key" in msg.lower() or "401" in msg:
                            st.caption("💡 Your API key appears invalid. Get a valid key at aistudio.google.com/app/apikey")
                        elif "403" in msg or "permission" in msg.lower():
                            st.caption("💡 Your key exists but the Gemini Embedding API is not enabled. Enable it in Google Cloud Console.")
                        elif "404" in msg:
                            st.caption("💡 The embedding model was not found. Check that your key has access to models/gemini-embedding-001.")
                except Exception as e:
                    st.error(f"Test failed: {e}")

    st.divider()

    # --- Department Filter ---
    st.markdown("**🔍 Department Filter**")
    st.caption("Auto-detects from your question, or override manually.")

    dept_options = {
        "🤖  Auto (Smart Routing)": "Auto",
        "🌴  Leave & Vacation": "leave",
        "💻  IT & Technology": "it",
        "💊  Benefits & Health": "benefits",
        "📋  General": "general",
    }
    selected_label = st.selectbox(
        "Filter by department",
        options=list(dept_options.keys()),
        index=0,
        label_visibility="collapsed",
    )
    department_filter = dept_options[selected_label]

    st.divider()

    # --- DB Status & Ingestion ---
    st.markdown("**🗄️ Knowledge Base**")
    db_path = Path("chroma_db")
    db_exists = db_path.exists() and any(db_path.iterdir()) if db_path.exists() else False

    if db_exists:
        st.markdown(
            "<div>Vector DB <span class='badge-active'>✓ Ready</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div>Vector DB <span class='badge-inactive'>✗ Not built</span></div>",
            unsafe_allow_html=True,
        )
        st.caption("Run ingestion to build the knowledge base.")

    if st.button("⚡ Run Ingestion", use_container_width=True):
        with st.spinner("Ingesting documents…"):
            try:
                result = subprocess.run(
                    [sys.executable, "ingest.py"],
                    capture_output=True,
                    text=True,
                    cwd=str(Path(__file__).parent),
                )
                if result.returncode == 0:
                    st.success("✅ Ingestion complete!")
                    st.session_state.db_ready = True
                    st.rerun()
                else:
                    st.error(f"Ingestion failed:\n{result.stderr[-800:]}")
            except Exception as e:
                st.error(f"Error running ingestion: {e}")

    st.divider()

    # --- Upload Documents ---
    st.markdown("**📤 Upload Documents**")
    st.caption("Upload HR policy files to add them to the knowledge base.")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "md", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="doc_uploader",
    )

    if uploaded_files:
        if st.button("⚡ Ingest Uploaded Files", use_container_width=True):
            data_dir = Path(__file__).parent / "data"
            data_dir.mkdir(exist_ok=True)
            saved_paths = []

            # Save each uploaded file to the data/ folder
            for uf in uploaded_files:
                dest = data_dir / uf.name
                dest.write_bytes(uf.getvalue())
                saved_paths.append(dest)

            with st.spinner(f"Ingesting {len(saved_paths)} file(s)…"):
                try:
                    result = subprocess.run(
                        [sys.executable, "ingest.py"]
                        + [arg for p in saved_paths for arg in ("--file", str(p))],
                        capture_output=True,
                        text=True,
                        cwd=str(Path(__file__).parent),
                    )
                    if result.returncode == 0:
                        st.success(
                            f"✅ {len(saved_paths)} file(s) ingested successfully!"
                        )
                        # Show what was uploaded
                        for p in saved_paths:
                            size_kb = round(p.stat().st_size / 1024, 1)
                            st.markdown(
                                f"<div class='upload-pill'>"
                                f"<span class='pill-icon'>📄</span>"
                                f"<span class='pill-name'>{p.name}</span>"
                                f"<span class='pill-size'>{size_kb} KB</span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                        st.session_state.db_ready = True
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed:\n{result.stderr[-600:]}")
                except Exception as e:
                    st.error(f"Upload error: {e}")

    st.divider()

    # --- Clear Chat ---
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.source_map = {}
        st.rerun()

    st.divider()

    # --- About ---
    st.markdown(
        """
        <div style='font-size:0.75rem; color:rgba(255,255,255,0.35); line-height:1.6;'>
        <b style='color:rgba(255,255,255,0.5);'>How to use</b><br>
        Ask any HR-related question. The assistant will retrieve relevant policy chunks and answer using only official documents.<br><br>
        <b style='color:rgba(255,255,255,0.5);'>Sample questions</b><br>
        • How many vacation days do I get?<br>
        • How do I connect to the VPN?<br>
        • What is the 401k match?<br>
        • How do I report misconduct?
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class='hr-header'>
        <h1>🏢 HR Policy Assistant</h1>
        <p>Ask questions about company policies, leave, benefits, and IT — grounded in official documents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Guard: require DB and API key
# ---------------------------------------------------------------------------
if not api_key:
    st.warning(
        "⚠️ **GOOGLE_API_KEY not found.** "
        "Please add it to your `.env` file and restart the app.",
        icon="🔑",
    )
    st.stop()

db_exists = (
    Path("chroma_db").exists()
    and any(Path("chroma_db").iterdir())
    if Path("chroma_db").exists()
    else False
)
if not db_exists:
    st.info(
        "📂 **Knowledge base not yet built.** "
        "Click **⚡ Run Ingestion** in the sidebar to index your documents.",
        icon="🗄️",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Render existing chat history
# ---------------------------------------------------------------------------
for i, message in enumerate(st.session_state.chat_history):
    with st.chat_message(message["role"], avatar="👤" if message["role"] == "user" else "🤖"):
        st.markdown(message["content"])

        # Render sources for assistant messages
        if message["role"] == "assistant" and i in st.session_state.source_map:
            sources = st.session_state.source_map[i]
            dept_used = message.get("department_used", "all")
            dept_color_map = {
                "leave": "dept-chip-leave",
                "it": "dept-chip-it",
                "benefits": "dept-chip-benefits",
                "general": "dept-chip-general",
                "all": "dept-chip-all",
            }
            dept_cls = dept_color_map.get(dept_used, "dept-chip-all")

            with st.expander(
                f"📄 Sources ({len(sources)}) — "
                f"Filter: {dept_used.upper()}",
                expanded=False,
            ):
                for src in sources:
                    snippet = src["snippet"][:280] + "…" if len(src["snippet"]) > 280 else src["snippet"]
                    st.markdown(
                        f"""
                        <div class='source-card'>
                            <div class='source-meta'>
                                📄 {src['document']}
                                {f"&nbsp;›&nbsp; {src['section']}" if src['section'] else ""}
                                &nbsp;|&nbsp; <span class='{dept_cls}'>{src['department'].upper()}</span>
                            </div>
                            <div class='source-snippet'>{snippet}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ---------------------------------------------------------------------------
# Chat input & response
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask about leave, IT, benefits, or general HR policy…"):

    # Append user message to history
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Build history list for chain (exclude the just-appended user message)
    chain_history = []
    for msg in st.session_state.chat_history[:-1]:
        chain_history.append({"role": msg["role"], "content": msg["content"]})

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Searching knowledge base…"):
            try:
                from chain import build_chain

                chain = build_chain()
                result = chain.invoke(
                    {
                        "question": prompt,
                        "chat_history": chain_history,
                        "department_override": department_filter,
                    }
                )

                answer = result["answer"]
                source_docs = result.get("source_documents", [])
                dept_used = result.get("department_used", "all")

                st.markdown(answer)

                # Build source data for display
                sources_data = []
                for doc in source_docs:
                    sources_data.append(
                        {
                            "document": doc.metadata.get("source", "Unknown"),
                            "section": doc.metadata.get("section", ""),
                            "department": doc.metadata.get("department", "general"),
                            "snippet": doc.page_content.strip(),
                        }
                    )

                # Store answer + dept info in history
                assistant_msg_index = len(st.session_state.chat_history)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "department_used": dept_used,
                    }
                )
                st.session_state.source_map[assistant_msg_index] = sources_data

                # Show sources inline
                if sources_data:
                    dept_color_map = {
                        "leave": "dept-chip-leave",
                        "it": "dept-chip-it",
                        "benefits": "dept-chip-benefits",
                        "general": "dept-chip-general",
                        "all": "dept-chip-all",
                    }
                    dept_cls = dept_color_map.get(dept_used, "dept-chip-all")

                    with st.expander(
                        f"📄 Sources ({len(sources_data)}) — Filter: {dept_used.upper()}",
                        expanded=False,
                    ):
                        for src in sources_data:
                            snippet = (
                                src["snippet"][:280] + "…"
                                if len(src["snippet"]) > 280
                                else src["snippet"]
                            )
                            st.markdown(
                                f"""
                                <div class='source-card'>
                                    <div class='source-meta'>
                                        📄 {src['document']}
                                        {f"&nbsp;›&nbsp; {src['section']}" if src['section'] else ""}
                                        &nbsp;|&nbsp; <span class='{dept_cls}'>{src['department'].upper()}</span>
                                    </div>
                                    <div class='source-snippet'>{snippet}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

            except Exception as e:
                err_str = str(e)
                # Categorise the error for a more helpful message
                if "500" in err_str or "internal" in err_str.lower():
                    title = "⚠️ Google API — Transient Server Error (500)"
                    detail = (
                        "Google's embedding/LLM service returned an internal error. "
                        "This is usually temporary.\n\n"
                        "**What to do:**\n"
                        "1. Wait 10–15 seconds and **ask your question again** — it usually resolves on its own.\n"
                        "2. Click **🔌 Test API Connection** in the sidebar to check if the API is reachable.\n"
                        "3. If it keeps failing, your API key may not have access to `models/gemini-embedding-001`. "
                        "Verify at [Google AI Studio](https://aistudio.google.com/app/apikey)."
                    )
                elif "401" in err_str or "unauthenticated" in err_str.lower() or "api_key" in err_str.lower():
                    title = "⚠️ Invalid API Key (401)"
                    detail = (
                        "Your `GOOGLE_API_KEY` is being rejected by Google.\n\n"
                        "**What to do:**\n"
                        "1. Get a fresh key at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey).\n"
                        "2. Update your `.env` file and **restart the app**."
                    )
                elif "403" in err_str or "permission" in err_str.lower():
                    title = "⚠️ Permission Denied (403)"
                    detail = (
                        "Your key is valid but doesn't have access to the Gemini Embedding API.\n\n"
                        "**What to do:**\n"
                        "Enable the **Generative Language API** in your "
                        "[Google Cloud Console](https://console.cloud.google.com/apis/library)."
                    )
                elif "404" in err_str:
                    title = "⚠️ Model Not Found (404)"
                    detail = (
                        "`models/gemini-embedding-001` was not found for your API key.\n\n"
                        "**What to do:**\n"
                        "Ensure your key is a **Google AI Studio** key (not a Cloud API key), "
                        "and that you have access to Gemini embedding models."
                    )
                else:
                    title = "⚠️ Unexpected Error"
                    detail = (
                        f"`{err_str}`\n\n"
                        "**Check that:**\n"
                        "- Your `GOOGLE_API_KEY` in `.env` is valid\n"
                        "- The knowledge base has been ingested (sidebar → Run Ingestion)\n"
                        "- All dependencies are installed (`pip install -r requirements.txt`)"
                    )

                st.error(f"**{title}**\n\n{detail}")
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": f"**{title}** — {detail}"}
                )
