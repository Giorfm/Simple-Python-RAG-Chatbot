"""
ingest.py
---------
Script untuk membaca dokumen sekolah (.txt), memecahnya jadi chunk kecil,
membuat embedding, dan menyimpannya ke ChromaDB (vector database).

Cara pakai:
    python ingest.py

Jalankan script ini setiap kali ada dokumen baru/berubah di folder documents/.
"""

import os
import glob
import chromadb
from sentence_transformers import SentenceTransformer

# ---------- KONFIGURASI ----------
DOCUMENTS_DIR = "documents"
CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "dokumen_sekolah"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # bagus untuk teks Bahasa Indonesia

CHUNK_SIZE = 400       # jumlah karakter per chunk (bisa disesuaikan)
CHUNK_OVERLAP = 80     # overlap antar chunk supaya konteks tidak terputus


def load_documents(folder_path):
    """Membaca semua file .txt di folder dan mengembalikan list (nama_file, isi_teks)."""
    documents = []
    for filepath in sorted(glob.glob(os.path.join(folder_path, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        filename = os.path.basename(filepath)
        documents.append((filename, content))
    return documents


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Memecah teks panjang menjadi potongan-potongan kecil (chunk) dengan overlap.
    Overlap penting supaya kalimat yang terpotong di batas chunk tidak kehilangan konteks.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def build_vector_database():
    print("Memuat model embedding... (mungkin butuh waktu di run pertama)")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Menghubungkan ke ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

    # Hapus koleksi lama kalau ada, supaya data tidak double saat re-run
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # cosine similarity untuk pencarian teks
    )

    print(f"Membaca dokumen dari folder '{DOCUMENTS_DIR}'...")
    documents = load_documents(DOCUMENTS_DIR)

    if not documents:
        print(f"⚠️  Tidak ada file .txt ditemukan di folder '{DOCUMENTS_DIR}'.")
        return

    all_chunks = []
    all_metadatas = []
    all_ids = []

    chunk_counter = 0
    for filename, content in documents:
        chunks = chunk_text(content)
        print(f"  - {filename}: {len(chunks)} chunk")

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": filename,
                "chunk_index": i
            })
            all_ids.append(f"chunk_{chunk_counter}")
            chunk_counter += 1

    print(f"\nTotal {len(all_chunks)} chunk akan di-embed...")
    embeddings = embedder.encode(all_chunks, show_progress_bar=True).tolist()

    print("Menyimpan ke ChromaDB...")
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas
    )

    print(f"\n✅ Selesai! {len(all_chunks)} chunk dari {len(documents)} dokumen berhasil disimpan.")
    print(f"Vector database tersimpan di folder: {CHROMA_DB_DIR}/")


if __name__ == "__main__":
    build_vector_database()
