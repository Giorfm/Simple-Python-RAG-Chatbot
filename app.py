"""
app.py
------
Frontend Streamlit untuk RAG Chatbot Dokumen Sekolah.

Cara jalankan:
    streamlit run app.py

Pastikan sudah menjalankan `python ingest.py` terlebih dahulu
dan sudah membuat file .env berisi ANTHROPIC_API_KEY.
"""

import streamlit as st
from rag_engine import RAGEngine

st.set_page_config(
    page_title="Chatbot Sekolah",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Chatbot Tanya Jawab Dokumen Sekolah")
st.caption("Tanya apa saja seputar tata tertib, PPDB, OSIS, ekstrakurikuler, dan akademik sekolah.")


@st.cache_resource
def load_engine():
    """Load RAG engine sekali saja (model embedding + koneksi ChromaDB), lalu di-cache."""
    return RAGEngine()


# Load engine dengan penanganan error kalau ChromaDB belum dibuat
try:
    engine = load_engine()
except Exception as e:
    st.error(
        "Gagal memuat vector database. Pastikan kamu sudah menjalankan `python ingest.py` "
        "terlebih dahulu untuk membangun database dari dokumen sekolah.\n\n"
        f"Detail error: {e}"
    )
    st.stop()

# Inisialisasi riwayat chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tampilkan riwayat chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📄 Sumber jawaban"):
                for src in message["sources"]:
                    st.markdown(
                        f"**{src['source']}** (kemiripan: {src['similarity_score']:.2f})\n\n"
                        f"> {src['text'][:200]}..."
                    )

# Input pertanyaan dari user
if prompt := st.chat_input("Tulis pertanyaanmu di sini..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Mencari jawaban dari dokumen sekolah..."):
            result = engine.ask(prompt)
            st.markdown(result["answer"])

            with st.expander("📄 Sumber jawaban"):
                for src in result["sources"]:
                    st.markdown(
                        f"**{src['source']}** (kemiripan: {src['similarity_score']:.2f})\n\n"
                        f"> {src['text'][:200]}..."
                    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })

# Sidebar informasi
with st.sidebar:
    st.header("ℹ️ Tentang Chatbot Ini")
    st.markdown("""
    Chatbot ini menggunakan teknik **RAG (Retrieval-Augmented Generation)**:

    1. Pertanyaan kamu diubah jadi embedding vector
    2. Sistem mencari chunk dokumen paling relevan di ChromaDB
    3. Chunk yang relevan dikirim ke Claude bersama pertanyaanmu
    4. Claude menjawab **hanya** berdasarkan dokumen tersebut

    **Dokumen yang tersedia:**
    - Tata Tertib Sekolah
    - FAQ PPDB
    - Panduan OSIS
    - Panduan Ekstrakurikuler
    - Panduan Akademik & Penilaian
    - Profil & Fasilitas Sekolah
    """)

    if st.button("🗑️ Hapus riwayat chat"):
        st.session_state.messages = []
        st.rerun()
