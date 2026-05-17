import streamlit as st
import os
import tempfile

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Safe imports — show a clear error instead of white screen ─────────────────
IMPORT_ERROR = None
try:
    from dotenv import load_dotenv
    load_dotenv()

    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # langchain-chroma (new package) preferred; fall back to langchain-community
    try:
        from langchain_chroma import Chroma
    except ImportError:
        from langchain_community.vectorstores import Chroma

except Exception as e:
    IMPORT_ERROR = e

# ── If imports failed, show a helpful error and stop ─────────────────────────
if IMPORT_ERROR:
    st.error("**Startup error — a required package failed to import.**")
    st.code(str(IMPORT_ERROR), language="text")
    st.info(
        "Run the following in your terminal, then restart Streamlit:\n\n"
        "```bash\n"
        "pip install streamlit python-dotenv \\\n"
        "    langchain langchain-mistralai langchain-community \\\n"
        "    langchain-chroma chromadb pypdf\n"
        "```"
    )
    st.stop()

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:        #0f0f11;
    --surface:   #18181d;
    --surface2:  #22222a;
    --border:    #2e2e3a;
    --accent:    #e8c97e;
    --accent2:   #c4a55a;
    --text:      #e8e8ec;
    --muted:     #7a7a8c;
    --user-bg:   #1e2235;
    --ai-bg:     #1a1f18;
    --ai-border: #3a4a30;
    --radius:    14px;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }

.rag-header { text-align: center; padding: 2rem 0 1rem; }
.rag-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    letter-spacing: -0.5px;
    color: var(--accent);
    margin: 0; line-height: 1.1;
}
.rag-header p {
    color: var(--muted); font-size: 0.95rem;
    font-weight: 300; margin-top: 0.4rem;
}
.divider { border: none; border-top: 1px solid var(--border); margin: 1rem 0; }

.chat-container {
    display: flex; flex-direction: column; gap: 1rem;
    padding: 0.5rem 0; max-height: 62vh; overflow-y: auto;
}
.user-msg {
    align-self: flex-end; background: var(--user-bg);
    border: 1px solid #2d3555;
    border-radius: var(--radius) var(--radius) 4px var(--radius);
    padding: 0.75rem 1.1rem; max-width: 78%;
    font-size: 0.93rem; line-height: 1.55;
    color: #d6dcf5;
}
.ai-msg {
    align-self: flex-start; background: var(--ai-bg);
    border: 1px solid var(--ai-border);
    border-radius: var(--radius) var(--radius) var(--radius) 4px;
    padding: 0.75rem 1.1rem; max-width: 82%;
    font-size: 0.93rem; line-height: 1.6;
    color: #d4e8cc;
}
.ai-label {
    font-size: 0.72rem; font-weight: 600; color: #7ab86a;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.35rem;
}
.user-label {
    font-size: 0.72rem; font-weight: 600; color: #7a9de8;
    letter-spacing: 0.08em; text-transform: uppercase;
    margin-bottom: 0.35rem; text-align: right;
}
.status-badge {
    display: inline-flex; align-items: center; gap: 0.45rem;
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 20px; padding: 0.3rem 0.85rem;
    font-size: 0.78rem; color: var(--muted); margin-bottom: 0.5rem;
}
.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
.dot-green  { background: #6fcf4a; box-shadow: 0 0 6px #6fcf4a88; }
.dot-orange { background: #f0a030; box-shadow: 0 0 6px #f0a03088; }

div[data-testid="stTextInput"] input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important; color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px #e8c97e22 !important;
}
.stButton > button {
    background: var(--accent) !important; color: #0f0f11 !important;
    border: none !important; border-radius: 10px !important;
    font-weight: 600 !important; font-family: 'DM Sans', sans-serif !important;
    transition: background 0.2s !important;
}
.stButton > button:hover { background: var(--accent2) !important; }
div[data-testid="stFileUploader"] {
    background: var(--surface2); border: 1.5px dashed var(--border);
    border-radius: var(--radius); padding: 0.5rem;
}
div[data-testid="stFileUploader"]:hover { border-color: var(--accent); }
div[data-testid="stExpander"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages"    not in st.session_state: st.session_state.messages    = []
if "vectorstore" not in st.session_state: st.session_state.vectorstore = None
if "pdf_name"    not in st.session_state: st.session_state.pdf_name    = None


# ── Build vectorstore ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_vectorstore(file_bytes: bytes, filename: str):
    """Index a PDF and return (vectorstore, n_chunks, n_pages)."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(file_bytes)
    tmp.flush()
    tmp.close()

    try:
        loader = PyPDFLoader(tmp.name)
        docs   = loader.load()
    finally:
        os.unlink(tmp.name)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks   = splitter.split_documents(docs)

    embedding_model = MistralAIEmbeddings(model="mistral-embed")
    chroma_dir = os.path.join(tempfile.gettempdir(), f"rag_chroma_{filename}")

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=chroma_dir,
    )
    return vs, len(chunks), len(docs)


# ── RAG answer ────────────────────────────────────────────────────────────────
def get_answer(query: str, vectorstore):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )
    docs    = retriever.invoke(query)
    context = "\n\n".join(d.page_content for d in docs)

    llm    = ChatMistralAI(model="mistral-small-2506")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant that answers questions based on the provided context. "
         "If the answer is not contained within the context, say you don't know."),
        ("human", "context: {context}\n\nquestion: {question}"),
    ])
    response = llm.invoke(prompt.invoke({"context": context, "question": query}))
    return response.content, docs


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="margin-bottom:1.2rem;">
        <span style="font-family:'DM Serif Display',serif;font-size:1.3rem;color:#e8c97e;">📚 PDF RAG</span>
        <div style="font-size:0.75rem;color:#7a7a8c;margin-top:2px;">Retrieval-Augmented Generation</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("**Upload your PDF**")

    uploaded_file = st.file_uploader(
        label="Drop a PDF here", type=["pdf"], label_visibility="collapsed"
    )

    if uploaded_file:
        file_bytes = uploaded_file.read()
        if st.session_state.pdf_name != uploaded_file.name:
            with st.spinner("📖 Reading & indexing PDF…"):
                try:
                    vs, n_chunks, n_pages = build_vectorstore(file_bytes, uploaded_file.name)
                    st.session_state.vectorstore = vs
                    st.session_state.pdf_name    = uploaded_file.name
                    st.session_state.messages    = []
                    st.success(f"✅ {n_pages} pages → {n_chunks} chunks indexed")
                except Exception as e:
                    st.error(f"**Indexing failed:** {e}")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    if st.session_state.vectorstore:
        name    = st.session_state.pdf_name or ""
        display = name[:26] + "…" if len(name) > 26 else name
        st.markdown(f"""
        <div class="status-badge">
            <span class="dot dot-green"></span> Active: {display}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-badge">
            <span class="dot dot-orange"></span> No PDF loaded
        </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    # ── Diagnostics (open this if something breaks) ────────────────────────
    with st.expander("🔧 Diagnostics", expanded=False):
        api_key = os.getenv("MISTRAL_API_KEY", "")
        if api_key:
            st.success(f"MISTRAL_API_KEY ✓ ({len(api_key)} chars)")
        else:
            st.error("MISTRAL_API_KEY not found — check your .env file")

        for pkg in ["chromadb", "langchain", "langchain_mistralai", "streamlit"]:
            try:
                mod = __import__(pkg)
                st.success(f"{pkg} {mod.__version__}")
            except Exception as e:
                st.error(f"{pkg}: {e}")

    st.markdown("""
    <div style="text-align:center;font-size:0.72rem;color:#44445a;margin-top:1rem;">
        Powered by Mistral AI · ChromaDB
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="rag-header">
    <h1>PDF Intelligence</h1>
    <p>Upload a document — ask anything within it</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────
chat_html = '<div class="chat-container">'
if not st.session_state.messages:
    chat_html += """
    <div style="text-align:center;padding:3rem 1rem;color:#44445a;">
        <div style="font-size:2.5rem;margin-bottom:0.8rem;">📄</div>
        <div style="font-size:0.9rem;">Upload a PDF in the sidebar,<br>then ask your first question.</div>
    </div>"""
else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_html += f"""
            <div class="user-msg">
                <div class="user-label">You</div>
                {msg["content"]}
            </div>"""
        else:
            chat_html += f"""
            <div class="ai-msg">
                <div class="ai-label">Assistant</div>
                {msg["content"]}
            </div>"""
chat_html += '</div>'
st.markdown(chat_html, unsafe_allow_html=True)

# ── Source chunks ─────────────────────────────────────────────────────────────
if st.session_state.messages and "sources" in st.session_state.messages[-1]:
    with st.expander("📎 Retrieved source chunks", expanded=False):
        for i, src in enumerate(st.session_state.messages[-1]["sources"], 1):
            pg = src.metadata.get("page", "?")
            st.markdown(f"**Chunk {i}** — page {pg}")
            st.caption(src.page_content[:400] + ("…" if len(src.page_content) > 400 else ""))
            if i < len(st.session_state.messages[-1]["sources"]):
                st.divider()

st.markdown("")

# ── Input row ─────────────────────────────────────────────────────────────────
col_input, col_btn = st.columns([8, 1])
with col_input:
    query = st.text_input(
        label="Ask a question",
        placeholder="What does the document say about…",
        label_visibility="collapsed",
        key="query_input",
    )
with col_btn:
    send = st.button("Send", use_container_width=True)

# ── Handle query ──────────────────────────────────────────────────────────────
if send and query:
    if not st.session_state.vectorstore:
        st.warning("⚠️ Please upload a PDF first using the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.spinner("Thinking…"):
            try:
                answer, sources = get_answer(query, st.session_state.vectorstore)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ Error: {e}",
                    "sources": [],
                })
        st.rerun()