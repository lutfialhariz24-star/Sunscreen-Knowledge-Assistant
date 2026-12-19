"""Sunscreen Knowledge Assistant — dark, purple Gradio workspace UI."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "mhsbloom-products.json"
INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", str(BASE_DIR / "faiss_sunscreen_index")))
N_DOCS_TO_EMBED = int(os.getenv("N_DOCS_TO_EMBED", "30"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.1-flash-lite")

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError(
        "GOOGLE_API_KEY belum diatur. Tambahkan API Key pada Environment Variables layanan hosting."
    )
if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET_PATH}")

_vector_store: FAISS | None = None
_vector_store_lock = threading.Lock()


def format_field(value: Any) -> str:
    if isinstance(value, list):
        items = [str(x).strip() for x in value if x is not None and str(x).strip()]
        return ", ".join(items) if items else "Tidak dicantumkan dalam dataset"
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Tidak dicantumkan dalam dataset"
    value = str(value).strip()
    return value if value else "Tidak dicantumkan dalam dataset"


def build_vector_store() -> FAISS:
    """Create FAISS from a deterministic sample and persist it locally."""
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset_info = json.load(file)
    products = dataset_info.get("products")
    if not isinstance(products, list):
        raise ValueError("Format dataset tidak sesuai: key 'products' harus berupa daftar.")

    df = pd.DataFrame(products)
    required = {"id", "name", "brand", "category"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")

    df_sunscreen = df[
        df["category"].fillna("").astype(str).str.strip().str.lower().eq("sunscreen")
    ].copy()
    df_sunscreen = (
        df_sunscreen.drop_duplicates(subset=["id"])
        .dropna(subset=["name", "brand"])
        .reset_index(drop=True)
    )
    if df_sunscreen.empty:
        raise ValueError("Tidak ditemukan produk dengan category = 'sunscreen'.")

    n_docs = min(N_DOCS_TO_EMBED, len(df_sunscreen))
    sample = df_sunscreen.sample(n=n_docs, random_state=42).reset_index(drop=True)
    documents: list[Document] = []
    for _, row in sample.iterrows():
        content = f"""Informasi produk sunscreen
Nama produk: {format_field(row.get('name'))}
Merek: {format_field(row.get('brand'))}
Negara asal merek: {format_field(row.get('brand_origin'))}
Kandungan utama: {format_field(row.get('key_ingredients'))}
Kebutuhan/concerns dalam katalog: {format_field(row.get('concerns'))}
Jenis kulit yang dituju menurut katalog: {format_field(row.get('skin_type'))}
Tekstur: {format_field(row.get('texture'))}
Informasi fragrance: {format_field(row.get('fragrance'))}
Kelompok harga: {format_field(row.get('price_band'))}
"""
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "product_id": str(row.get("id", "")),
                    "product_name": str(row.get("name", "")),
                    "brand": str(row.get("brand", "")),
                    "brand_origin": format_field(row.get("brand_origin")),
                    "category": "sunscreen",
                    "source_url": format_field(row.get("url")),
                    "source_name": "MHS BLOOM",
                },
            )
        )

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    store = FAISS.from_documents(documents=documents, embedding=embeddings)
    INDEX_PATH.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_PATH))
    print(f"FAISS siap: {store.index.ntotal} dokumen; embedding={EMBEDDING_MODEL}")
    return store


def get_vector_store() -> FAISS:
    global _vector_store
    if _vector_store is None:
        with _vector_store_lock:
            if _vector_store is None:
                embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
                faiss_file = INDEX_PATH / "index.faiss"
                pkl_file = INDEX_PATH / "index.pkl"
                if faiss_file.exists() and pkl_file.exists():
                    # This index is generated and stored by this application from its own dataset.
                    _vector_store = FAISS.load_local(
                        str(INDEX_PATH), embeddings, allow_dangerous_deserialization=True
                    )
                    print(f"FAISS dimuat dari cache lokal: {_vector_store.index.ntotal} dokumen")
                else:
                    _vector_store = build_vector_store()
    return _vector_store


@tool
def search_sunscreen_rag(query: str) -> str:
    """Cari dan verifikasi informasi produk sunscreen dalam katalog MHS BLOOM.
    Gunakan untuk semua pertanyaan faktual tentang produk, termasuk atribut yang
    mungkin tidak tersedia seperti harga pasti, stok, atau nomor BPOM.
    """
    docs = get_vector_store().similarity_search(query, k=4)
    if not docs:
        return "Tidak ditemukan dokumen sunscreen yang relevan dalam katalog."
    chunks = []
    for i, doc in enumerate(docs, start=1):
        chunks.append(
            f"Dokumen {i}\n{doc.page_content}\n"
            f"Product ID: {doc.metadata.get('product_id', 'Tidak tersedia')}\n"
            f"Referensi: {doc.metadata.get('source_url', 'Tidak tersedia')}"
        )
    return "\n\n".join(chunks)


SYSTEM_PROMPT = """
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
agent = create_agent(model=llm, tools=[search_sunscreen_rag], system_prompt=SYSTEM_PROMPT)


def extract_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "") for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return str(content)


def normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role, content = item.get("role"), item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                normalized.append({"role": role, "content": content})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_text, assistant_text = item
            if isinstance(user_text, str) and user_text.strip():
                normalized.append({"role": "user", "content": user_text})
            if isinstance(assistant_text, str) and assistant_text.strip():
                normalized.append({"role": "assistant", "content": assistant_text})
    return normalized


def sunscreen_chat(message: str, history: list[Any] | None) -> str:
    if not message or not message.strip():
        return "Silakan masukkan pertanyaan tentang produk sunscreen."
    messages = normalize_history(history)
    messages.append({"role": "user", "content": message.strip()})
    try:
        result = agent.invoke({"messages": messages})
        answer = extract_text(result["messages"][-1])
        references: list[str] = []
        for msg in result.get("messages", []):
            if getattr(msg, "type", "") == "tool":
                for line in str(msg.content).splitlines():
                    if line.strip().startswith("Referensi:"):
                        url = line.split("Referensi:", 1)[1].strip().rstrip(".,;)")
                        if url.startswith("https://") and url not in references:
                            references.append(url)
        if references and not all(url in answer for url in references):
            answer += "\n\n**Referensi dokumen hasil retrieval (FAISS):**\n"
            answer += "\n".join(f"- {url}" for url in references)
        return answer
    except Exception as exc:  # show a useful error without exposing credentials
        print(f"Chat request failed: {type(exc).__name__}: {exc}")
        return (
            "Maaf, permintaan belum berhasil diproses. Periksa koneksi aplikasi, "
            "konfigurasi API Key, dan ketersediaan layanan Gemini, lalu coba kembali."
        )


def submit_message(message: str, history: list[Any] | None):
    if not message or not message.strip():
        return gr.update(), "", gr.update()
    old_history = list(history or [])
    answer = sunscreen_chat(message, old_history)
    updated = old_history + [
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": answer},
    ]
    return gr.update(value=updated, visible=True), "", gr.update(visible=False)


def start_new_chat():
    return gr.update(value=[], visible=False), "", gr.update(visible=True), "Percakapan baru dimulai."


def prompt_value(question: str):
    return question


def export_conversation(history: list[Any] | None):
    lines = ["# Sunscreen Knowledge Assistant — Riwayat Percakapan", ""]
    for item in history or []:
        if isinstance(item, dict):
            role = "Pengguna" if item.get("role") == "user" else "Assistant"
            content = item.get("content", "")
            lines.extend([f"## {role}", str(content), ""])
    with tempfile.NamedTemporaryFile("w", suffix=".md", prefix="sunscreen-chat-", delete=False, encoding="utf-8") as f:
        f.write("\n".join(lines))
        return gr.update(value=f.name, visible=True)


CSS = r"""
:root { --ink:#f4eff8; --muted:#a9a1b2; --purple:#a855f7; }
body, .gradio-container { background:#c6a4ca !important; }
.gradio-container { max-width:1500px !important; padding:22px !important; color:var(--ink) !important; }
#app-shell { min-height:calc(100vh - 44px); background:#08070b; border:1px solid #2a2031; border-radius:26px; overflow:hidden; box-shadow:0 24px 90px rgba(20,6,28,.45); gap:0 !important; }
#sidebar { background:#050507; padding:24px 18px 18px; min-width:242px; max-width:242px; border-right:1px solid #211b27; gap:12px; }
#brand { font-size:19px; font-weight:700; color:#fff; padding:4px 5px 18px; }
#brand .brand-mark { display:inline-flex; width:30px;height:30px; border-radius:50%;align-items:center;justify-content:center; margin-right:8px; background:linear-gradient(135deg,#fff,#b88bff 55%,#5933a1);color:#160c20; }
#sidebar .nav-btn button { background:transparent !important; border:0 !important; color:#d6cfdf !important; text-align:left !important; justify-content:flex-start !important; box-shadow:none !important; border-radius:9px !important; }
#sidebar .nav-btn button:hover { background:#211a28 !important; }
#sidebar .nav-active button { background:#302936 !important; color:#fff !important; }
#side-label { color:#928b9a; font-size:12px; margin:12px 0 2px; }
#side-bottom { margin-top:auto; background:linear-gradient(145deg,#17121c,#100d14);border:1px solid #28202e;border-radius:16px;padding:16px;color:#ded6e7; }
#workspace { flex:1; min-width:0; padding:22px 28px 24px; background:radial-gradient(ellipse at 68% 17%,rgba(102,43,122,.46),transparent 42%),radial-gradient(ellipse at 22% 80%,rgba(52,27,66,.38),transparent 42%),linear-gradient(135deg,#100b15,#0b0910 55%,#130c1a); gap:14px; }
#topbar { align-items:center; min-height:42px; }
#topbar .top-pill button { background:#09080c !important; border:1px solid #2d2634 !important; color:#eee8f4 !important; border-radius:22px !important; }
#topbar .top-pill button:hover { border-color:#8b5ab2 !important; }
#topbar .top-label { color:#b7adbf; font-size:12px; }
#hero { min-height:270px; align-items:center; justify-content:center; text-align:center; padding:34px 15px 20px; }
#orb { width:70px;height:70px;border-radius:50%;margin:0 auto 18px;background:radial-gradient(circle at 32% 25%,#f6d7ff 0%,#c77bff 15%,#6c35a7 43%,#25235d 74%,#15102a 100%);box-shadow:0 0 24px #9e45e7,0 0 65px rgba(147,52,205,.38),inset -9px -10px 18px rgba(0,0,0,.5),inset 5px 4px 10px rgba(255,255,255,.42); }
#hero h1 { color:#f5eff9; font-size:30px; font-weight:500; letter-spacing:-.7px; margin:0 0 8px; }
#hero p { color:#a99daf; font-size:13px; margin:0; }
#prompt-row { max-width:780px; margin:0 auto; justify-content:center; }
#prompt-row button { background:#09080d !important;border:1px solid #30263a !important;color:#ded4e8 !important;border-radius:20px !important;font-size:12px !important; }
#prompt-row button:hover { background:#24172e !important;border-color:#9250bd !important; }
#chatbox { background:rgba(9,7,12,.72) !important;border:1px solid #33283c !important;border-radius:18px !important; }
#composer { max-width:800px; width:100%; margin:0 auto; background:#1b151f; border:1px solid #56445d; border-radius:19px; padding:10px 12px 8px; box-shadow:0 12px 40px rgba(0,0,0,.24); }
#composer textarea { background:transparent !important;color:#fff !important;border:0 !important;box-shadow:none !important;font-size:14px !important; }
#composer textarea::placeholder { color:#8f8496 !important; }
#send-btn button { background:linear-gradient(135deg,#b35bf4,#7627b4) !important;color:#fff !important;border:0 !important;border-radius:50% !important;width:42px !important;height:42px !important;min-width:42px !important; }
#utility-row { max-width:800px; width:100%;margin:0 auto;align-items:center; }
#utility-row button { background:transparent !important;border:0 !important;color:#aaa0b3 !important;font-size:12px !important;box-shadow:none !important; }
#feature-cards { max-width:800px;width:100%;margin:0 auto; }
.feature-card { min-height:105px;padding:15px;border:1px solid #29222f;border-radius:15px;background:linear-gradient(145deg,rgba(17,13,22,.96),rgba(9,8,13,.92)); }
.feature-card .feature-icon { color:#c99cf2;font-size:18px;margin-bottom:8px; }
.feature-card strong { color:#f1eaf6;font-size:13px; }
.feature-card p { color:#9d94a5;font-size:11px;line-height:1.45;margin:6px 0 0; }
#settings-panel { border:1px solid #31273a;background:#110d15;border-radius:12px;padding:10px 14px; }
#download-file { color:#d8cae2; }
footer { display:none !important; }
@media (max-width: 800px) {
  .gradio-container { padding:0 !important; }
  #app-shell { border-radius:0; min-height:100vh; }
  #sidebar { min-width:76px;max-width:76px;padding:14px 7px; }
  #brand { font-size:0; text-align:center; }
  #brand .brand-mark { margin:0; }
  #sidebar .nav-btn button { font-size:0 !important;justify-content:center !important;padding:10px 4px !important; }
  #sidebar .nav-btn button:after { content:'•';font-size:16px; }
  #side-bottom { display:none; }
  #workspace { padding:14px 12px; }
  #hero h1 { font-size:23px; }
}
"""

with gr.Blocks(title="Sunscreen Knowledge Assistant") as demo:
    with gr.Row(elem_id="app-shell", equal_height=False):
        with gr.Column(elem_id="sidebar", scale=0):
            gr.HTML('<div id="brand"><span class="brand-mark">✦</span>Sunwise</div>')
            new_chat_btn = gr.Button("＋  New Chat", elem_classes=["nav-btn", "nav-active"])
            gr.HTML('<div id="side-label">WORKSPACE</div>')
            chat_nav = gr.Button("◉  Chat", elem_classes=["nav-btn", "nav-active"])
            catalog_nav = gr.Button("▤  Product Catalog", elem_classes=["nav-btn"])
            source_nav = gr.Button("▧  RAG Sources", elem_classes=["nav-btn"])
            gr.HTML('<div id="side-label">PROJECT</div>')
            gr.Markdown("**Sunscreen Knowledge Assistant**  \n<small>Agentic AI · RAG Workspace</small>")
            sidebar_info = gr.Markdown("", elem_id="side-info")
            gr.HTML(
                '<div id="side-bottom"><div style="font-size:18px;margin-bottom:8px">✧</div>'
                '<b>Powered by Gemini</b><p style="font-size:11px;color:#9f96a8;line-height:1.5;margin:6px 0 0">'
                'FAISS retrieval · MHS BLOOM catalog · Source-grounded answers</p></div>'
            )

        with gr.Column(elem_id="workspace", scale=1):
            with gr.Row(elem_id="topbar"):
                with gr.Column(scale=1, min_width=170):
                    model_selector = gr.Dropdown(
                        choices=["Gemini 3.1 Flash Lite"],
                        value="Gemini 3.1 Flash Lite",
                        label=None,
                        interactive=False,
                        container=False,
                        scale=1,
                    )
                with gr.Row(scale=0, elem_classes=["top-pill"]):
                    with gr.Accordion("Configuration  ⚙", open=False, elem_id="settings-panel"):
                        gr.Markdown(
                            f"**Chat model:** `{CHAT_MODEL}`  \
"
                            f"**Embedding model:** `{EMBEDDING_MODEL}`  \
"
                            f"**Vector database:** `FAISS`  \
"
                            f"**Indexed product limit:** `{N_DOCS_TO_EMBED}` dokumen  \
"
                            "**Data source:** MHS BLOOM sunscreen catalog"
                        )
                    export_btn = gr.Button("Export  ↥")

            with gr.Column(elem_id="hero") as welcome_panel:
                gr.HTML('<div id="orb"></div>')
                gr.Markdown(
                    "<h1>Ready to Explore Sunscreen?</h1>"
                    "<p>Tanyakan tentang produk, kandungan, tekstur, dan karakteristik sunscreen dari katalog.</p>"
                )
                with gr.Row(elem_id="prompt-row"):
                    ex1 = gr.Button("✧  Find sunscreen")
                    ex2 = gr.Button("◈  Compare products")
                    ex3 = gr.Button("⌕  Check ingredients")

            chatbot = gr.Chatbot(
                value=[],
                height=430,
                show_label=False,
                elem_id="chatbox",
                visible=False,
                avatar_images=(None, None),
            )

            with gr.Column(elem_id="composer"):
                with gr.Row():
                    message_box = gr.Textbox(
                        placeholder="Ask about sunscreen products...",
                        show_label=False,
                        lines=2,
                        max_lines=5,
                        container=False,
                        scale=1,
                    )
                    send_btn = gr.Button("↑", elem_id="send-btn", scale=0, min_width=44)
                with gr.Row(elem_id="utility-row"):
                    gr.Markdown("✦  **RAG-powered answers**  ·  Sources included")
                    gr.Markdown("<span style='color:#8e8498;font-size:11px'>Enter untuk mengirim</span>")

            with gr.Row(elem_id="feature-cards"):
                gr.HTML('<div class="feature-card"><div class="feature-icon">◉</div><strong>Product Finder</strong><p>Temukan sunscreen berdasarkan jenis kulit dan kebutuhan yang tercantum di katalog.</p></div>')
                gr.HTML('<div class="feature-card"><div class="feature-icon">⌘</div><strong>Product Insights</strong><p>Telusuri kandungan, tekstur, fragrance, dan karakteristik produk.</p></div>')
                gr.HTML('<div class="feature-card"><div class="feature-icon">↗</div><strong>Source References</strong><p>Lihat tautan produk yang menjadi dasar jawaban dari hasil retrieval.</p></div>')

            download_file = gr.File(label="Unduh riwayat percakapan", visible=False, elem_id="download-file")

    send_btn.click(
        submit_message,
        inputs=[message_box, chatbot],
        outputs=[chatbot, message_box, welcome_panel],
    )
    message_box.submit(
        submit_message,
        inputs=[message_box, chatbot],
        outputs=[chatbot, message_box, welcome_panel],
    )
    new_chat_btn.click(
        start_new_chat,
        outputs=[chatbot, message_box, welcome_panel, sidebar_info],
    )
    chat_nav.click(lambda: "Kamu sedang berada di ruang percakapan Sunscreen Knowledge Assistant.", outputs=sidebar_info)
    catalog_nav.click(
        lambda: f"**Product catalog**\n\nDataset MHS BLOOM berisi produk sunscreen. Agent mengindeks hingga {N_DOCS_TO_EMBED} dokumen secara deterministik.",
        outputs=sidebar_info,
    )
    source_nav.click(
        lambda: "**RAG sources**\n\nJawaban faktual dicari melalui FAISS dan merujuk pada URL halaman produk MHS BLOOM.",
        outputs=sidebar_info,
    )
    ex1.click(lambda: prompt_value("Carikan sunscreen untuk kulit berminyak."), outputs=message_box)
    ex2.click(lambda: prompt_value("Bandingkan dua produk sunscreen berdasarkan tekstur dan jenis kulit yang dituju."), outputs=message_box)
    ex3.click(lambda: prompt_value("Apa kandungan utama Bee Sun Safe Hydra Sensitive Face Cream SPF50 dari Apivita?"), outputs=message_box)
    export_btn.click(export_conversation, inputs=chatbot, outputs=download_file)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "10000"))
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
        theme=gr.themes.Base(primary_hue="purple", secondary_hue="violet", neutral_hue="zinc"),
        css=CSS,
    )
