from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "mhsbloom-products.json"
N_DOCS_TO_EMBED = int(os.getenv("N_DOCS_TO_EMBED", "30"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")

st.set_page_config(
    page_title="Sunscreen Knowledge Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
:root { color-scheme: dark; }
.stApp { background: radial-gradient(ellipse at 72% 8%, rgba(106,48,132,.32), transparent 42%), linear-gradient(135deg,#100b15,#09080d 62%,#160d1d); color:#f4eff8; font-family:'DM Sans',sans-serif; }
.stAppHeader, header[data-testid="stHeader"] { background:rgba(9,7,13,.92) !important; }
[data-testid="stSidebar"] { background:#050507; border-right:1px solid #302638; }
[data-testid="stSidebar"] > div:first-child { padding:1.25rem 1rem 1.5rem; }
[data-testid="stSidebar"] * { color:#eee7f5; }
[data-testid="stSidebar"] .brand { display:flex; align-items:center; gap:11px; margin:0 0 1.15rem .05rem; padding:.25rem 0; color:#fff; font-size:1.38rem; font-weight:700; letter-spacing:-.3px; line-height:1.2; }
.brand-mark { display:inline-flex; flex:0 0 42px; width:42px; height:42px; border-radius:50%; align-items:center; justify-content:center; color:#fff; background:radial-gradient(circle at 30% 25%,#f4d9ff,#bd83ff 38%,#6b39a8 72%,#24133b); box-shadow:0 0 18px rgba(168,85,247,.5),inset -5px -6px 10px rgba(0,0,0,.25); font-size:1.25rem; }
[data-testid="stSidebar"] .stButton > button { min-height:2.65rem; border-radius:13px; border:1px solid #60456e; background:linear-gradient(110deg,#211629,#2a1b35); color:#f5eaff !important; font-weight:600; }
[data-testid="stSidebar"] .stButton > button:hover { border-color:#c084fc; background:#342044; }
.sidebar-label { color:#9f91aa; font-size:.72rem; font-weight:700; letter-spacing:.09em; margin:.25rem 0 .6rem; }
.sidebar-nav { color:#e8deef; font-size:.94rem; line-height:2.25; }
.sidebar-project { color:#f4edf8; font-size:1rem; font-weight:700; line-height:1.45; margin:.25rem 0 .35rem; }
.sidebar-subtitle { color:#a99daf; font-size:.82rem; margin-bottom:.8rem; }
.config-card { border:1px solid #493653; background:linear-gradient(145deg,#17101e,#100c15); border-radius:13px; padding:13px 14px; margin:.4rem 0 1.1rem; }
.config-title { color:#e9d8f7; font-size:.83rem; font-weight:700; letter-spacing:.06em; margin-bottom:10px; }
.config-row { display:flex; justify-content:space-between; gap:8px; padding:6px 0; border-bottom:1px solid rgba(160,130,180,.14); color:#bcaec8; font-size:.76rem; }
.config-row:last-child { border-bottom:0; }
.config-row b { color:#f4eafa; font-weight:600; text-align:right; }
.block-container { max-width:1200px; padding-top:1.3rem; padding-bottom:2rem; }
.topline { display:flex; justify-content:space-between; align-items:center; color:#cfc3d8; font-size:.85rem; margin-bottom:2rem; }
.hero { text-align:center; padding:4.2rem 1rem 2rem; }
.orb { width:74px; height:74px; border-radius:50%; margin:0 auto 1.4rem; background:radial-gradient(circle at 32% 25%,#f6d7ff 0%,#c77bff 15%,#6c35a7 43%,#25235d 74%,#15102a 100%); box-shadow:0 0 24px #9e45e7,0 0 65px rgba(147,52,205,.38),inset -9px -10px 18px rgba(0,0,0,.5),inset 5px 4px 10px rgba(255,255,255,.42); }
.hero h1 { color:#f5eff9; font-size:2rem; font-weight:600; letter-spacing:-.7px; margin:0 0 .55rem; }
.hero p { color:#c1b4cb; font-size:.95rem; }
.feature { min-height:125px; padding:17px; border:1px solid #493653; border-radius:15px; background:linear-gradient(145deg,rgba(32,22,40,.98),rgba(15,11,20,.96)); }
.feature .ico { color:#d6a8ff; font-size:1.3rem; margin-bottom:8px; }
.feature strong { color:#f7f0fb; font-size:.95rem; }
.feature p { color:#c7bacf; font-size:.78rem; line-height:1.5; margin:.45rem 0 0; }
div[data-testid="stChatMessage"] { background:rgba(24,16,31,.94); border:1px solid #493653; border-radius:15px; color:#f4edf8; }
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] li { color:#f4edf8; }
/* Keep the composer dark instead of the default white Streamlit footer. */
div[data-testid="stBottom"], div[data-testid="stBottom"] > div, .stBottomBlockContainer { background:rgba(9,7,13,.98) !important; }
/* Chat composer: light input surface with dark, readable typed text. */
div[data-testid="stChatInput"] { background:#ffffff !important; border:1px solid #a879d8 !important; border-radius:15px !important; box-shadow:0 0 0 1px rgba(192,132,252,.10); }
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] div[data-baseweb="textarea"],
div[data-testid="stChatInput"] div[data-baseweb="base-input"] { background:#ffffff !important; }
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] textarea[data-testid="stChatInputTextArea"] { background:#ffffff !important; color:#241b2b !important; -webkit-text-fill-color:#241b2b !important; caret-color:#7c3aed !important; }
div[data-testid="stChatInput"] textarea::placeholder,
div[data-testid="stChatInput"] textarea[data-testid="stChatInputTextArea"]::placeholder { color:#756b7d !important; -webkit-text-fill-color:#756b7d !important; opacity:1 !important; }
div[data-testid="stChatInput"] button { background:#8b5cf6 !important; color:#fff !important; border:0 !important; border-radius:10px !important; }
div[data-testid="stChatInput"] button:hover { background:#a78bfa !important; }
.stButton > button { border-radius:20px; border:1px solid #60456e; background:#211629; color:#f4eafa !important; }
.stButton > button:hover { border-color:#c084fc; color:#fff !important; background:#342044; }
hr { border-color:#302638; }
footer {visibility:hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GOOGLE_API_KEY", "")).strip()
        except Exception:
            key = ""
    return key


def _format_field(value: Any) -> str:
    if isinstance(value, list):
        values = [str(x).strip() for x in value if x is not None and str(x).strip()]
        return ", ".join(values) if values else "Tidak dicantumkan dalam dataset"
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Tidak dicantumkan dalam dataset"
    value = str(value).strip()
    return value if value else "Tidak dicantumkan dalam dataset"


@st.cache_resource(show_spinner="Menyiapkan embedding, FAISS, dan agent...")
def get_agent(api_key: str, dataset_file: str, n_docs: int):
    os.environ["GOOGLE_API_KEY"] = api_key
    dataset_path = Path(dataset_file)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path.name}")

    with dataset_path.open("r", encoding="utf-8") as f:
        dataset_info = json.load(f)
    products = dataset_info.get("products")
    if not isinstance(products, list):
        raise ValueError("Format dataset tidak sesuai: key 'products' harus berupa daftar.")

    df = pd.DataFrame(products)
    required = {"id", "name", "brand", "category"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")

    df = df[df["category"].fillna("").astype(str).str.strip().str.lower().eq("sunscreen")].copy()
    df = df.drop_duplicates(subset=["id"]).dropna(subset=["name", "brand"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Tidak ditemukan produk dengan category = 'sunscreen'.")

    sample = df.sample(n=min(n_docs, len(df)), random_state=42).reset_index(drop=True)
    documents = []
    for _, row in sample.iterrows():
        content = f"""Informasi produk sunscreen
Nama produk: {_format_field(row.get('name'))}
Merek: {_format_field(row.get('brand'))}
Negara asal merek: {_format_field(row.get('brand_origin'))}
Kandungan utama: {_format_field(row.get('key_ingredients'))}
Kebutuhan/concerns dalam katalog: {_format_field(row.get('concerns'))}
Jenis kulit yang dituju menurut katalog: {_format_field(row.get('skin_type'))}
Tekstur: {_format_field(row.get('texture'))}
Informasi fragrance: {_format_field(row.get('fragrance'))}
Kelompok harga: {_format_field(row.get('price_band'))}
"""
        documents.append(Document(page_content=content, metadata={
            "product_id": str(row.get("id", "")),
            "product_name": str(row.get("name", "")),
            "brand": str(row.get("brand", "")),
            "source_url": _format_field(row.get("url")),
            "source_name": "MHS BLOOM",
        }))

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(documents=documents, embedding=embeddings)

    @tool
    def search_sunscreen_rag(query: str) -> str:
        """Cari dan verifikasi informasi produk sunscreen dalam katalog MHS BLOOM. Gunakan untuk semua pertanyaan faktual, termasuk atribut yang mungkin tidak tersedia seperti harga pasti, stok, atau nomor BPOM."""
        docs = vector_store.similarity_search(query, k=4)
        if not docs:
            return "Tidak ditemukan dokumen sunscreen yang relevan dalam katalog."
        results = []
        for i, doc in enumerate(docs, start=1):
            results.append(
                f"Dokumen {i}\n{doc.page_content}\n"
                f"Product ID: {doc.metadata.get('product_id', 'Tidak tersedia')}\n"
                f"Referensi: {doc.metadata.get('source_url', 'Tidak tersedia')}"
            )
        return "\n\n".join(results)

    system_prompt = """
Kamu adalah Sunscreen Knowledge Assistant yang menjawab dalam bahasa Indonesia.
Gunakan search_sunscreen_rag untuk setiap pertanyaan faktual tentang produk atau katalog,
termasuk ketika informasi seperti harga pasti, stok, dan nomor BPOM mungkin tidak tersedia.
Jangan menyatakan informasi tidak tersedia sebelum memeriksa dokumen melalui tool.
Gunakan hasil tool sebagai dasar jawaban. Cantumkan nama produk, merek, dan URL referensi.
Jangan mengarang informasi yang tidak ditemukan. Jika atribut tidak tersedia, nyatakan dengan jelas.
Skin type dan concerns merupakan deskripsi katalog, bukan diagnosis medis.
Jangan menjamin kecocokan produk untuk kondisi medis dan jangan mengklaim katalog mewakili
seluruh produk yang tersedia di Indonesia. Sapaan umum boleh dijawab tanpa tool.
"""
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)
    agent = create_agent(model=llm, tools=[search_sunscreen_rag], system_prompt=system_prompt)
    return agent, len(documents)


def _extract_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text")
    return str(content)


def answer_question(agent, history: list[dict[str, str]], question: str) -> str:
    messages = history + [{"role": "user", "content": question}]
    result = agent.invoke({"messages": messages})
    answer = _extract_text(result["messages"][-1])
    references = []
    for msg in result.get("messages", []):
        if getattr(msg, "type", "") == "tool":
            for line in str(msg.content).splitlines():
                if line.strip().startswith("Referensi:"):
                    url = line.split("Referensi:", 1)[1].strip().rstrip(".,;)")
                    if url.startswith("https://") and url not in references:
                        references.append(url)
    if references and not any(url in answer for url in references):
        answer += "\n\n**Referensi dokumen hasil retrieval (FAISS):**\n" + "\n".join(f"- {url}" for url in references)
    return answer


# Sidebar
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">✦</span><span>Sunwise</span></div>', unsafe_allow_html=True)
    if st.button("＋  New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown('<div class="sidebar-label">WORKSPACE</div><div class="sidebar-nav">◉ &nbsp; Chat<br>▤ &nbsp; Product Catalog<br>▧ &nbsp; RAG Sources</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="sidebar-label">PROJECT</div><div class="sidebar-project">Sunscreen Knowledge Assistant</div><div class="sidebar-subtitle">Agentic AI · RAG Workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="config-card"><div class="config-title">CONFIGURATION</div>'
        f'<div class="config-row"><span>Chat model</span><b>{CHAT_MODEL}</b></div>'
        f'<div class="config-row"><span>Embedding</span><b>{EMBEDDING_MODEL}</b></div>'
        '<div class="config-row"><span>Vector database</span><b>FAISS</b></div>'
        f'<div class="config-row"><span>Indexed products</span><b>{N_DOCS_TO_EMBED}</b></div>'
        '<div class="config-row"><span>Data source</span><b>MHS BLOOM</b></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**✧ Powered by Gemini**")
    st.caption("FAISS retrieval · MHS BLOOM catalog · Source-grounded answers")

st.markdown(
    '<div class="topline"><span>✦ &nbsp; Sunscreen Knowledge Assistant</span><span>Gemini AI &nbsp; · &nbsp; RAG Workspace</span></div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

api_key = get_api_key()
agent = None
indexed_count = 0
if not api_key:
    st.error("GOOGLE_API_KEY belum diatur. Tambahkan melalui App settings → Secrets di Streamlit Community Cloud.")
else:
    try:
        agent, indexed_count = get_agent(api_key, str(DATASET_PATH), N_DOCS_TO_EMBED)
    except Exception as exc:
        st.error(f"Gagal menyiapkan agent RAG: {type(exc).__name__}: {exc}")

if not st.session_state.messages:
    st.markdown(
        '<div class="hero"><div class="orb"></div><h1>Ready to Explore Sunscreen?</h1>'
        '<p>Tanyakan tentang produk, kandungan, tekstur, dan karakteristik sunscreen dari katalog.</p></div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    prompts = [
        "Carikan sunscreen untuk kulit berminyak.",
        "Bandingkan dua produk sunscreen berdasarkan tekstur dan jenis kulit yang dituju.",
        "Apa kandungan utama Bee Sun Safe Hydra Sensitive Face Cream SPF50 dari Apivita?",
    ]
    labels = ["✧  Find sunscreen", "◈  Compare products", "⌕  Check ingredients"]
    for col, label, prompt in zip((c1, c2, c3), labels, prompts):
        with col:
            if st.button(label, use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

if agent is not None:
    question = st.chat_input("Ask about sunscreen products...")
    if "pending_prompt" in st.session_state:
        question = st.session_state.pop("pending_prompt")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Mencari informasi pada katalog sunscreen..."):
                try:
                    prior_history = st.session_state.messages[:-1]
                    response = answer_question(agent, prior_history, question)
                    st.markdown(response)
                except Exception as exc:
                    response = "Maaf, pertanyaan belum berhasil diproses. Periksa konfigurasi API Key dan ketersediaan layanan Gemini, lalu coba kembali."
                    st.error(response)
                    st.caption(f"Detail teknis: {type(exc).__name__}: {exc}")
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

st.markdown("---")
f1, f2, f3 = st.columns(3)
with f1:
    st.markdown('<div class="feature"><div class="ico">◉</div><strong>Product Finder</strong><p>Temukan sunscreen berdasarkan jenis kulit dan kebutuhan yang tercantum di katalog.</p></div>', unsafe_allow_html=True)
with f2:
    st.markdown('<div class="feature"><div class="ico">⌘</div><strong>Product Insights</strong><p>Telusuri kandungan, tekstur, fragrance, dan karakteristik produk.</p></div>', unsafe_allow_html=True)
with f3:
    st.markdown('<div class="feature"><div class="ico">↗</div><strong>Source References</strong><p>Lihat tautan produk yang menjadi dasar jawaban dari hasil retrieval.</p></div>', unsafe_allow_html=True)

if st.session_state.messages:
    transcript = "# Sunscreen Knowledge Assistant — Riwayat Percakapan\n\n"
    for item in st.session_state.messages:
        title = "Pengguna" if item["role"] == "user" else "Assistant"
        transcript += f"## {title}\n{item['content']}\n\n"
    st.download_button("Export conversation", transcript, file_name="sunscreen-chat.md", mime="text/markdown")
