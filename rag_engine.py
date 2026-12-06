"""
rag_engine.py
-------------
Berisi fungsi-fungsi inti RAG (Retrieval-Augmented Generation):
1. retrieve()  -> cari chunk paling relevan dari ChromaDB berdasarkan pertanyaan
2. generate()  -> kirim chunk + pertanyaan ke Claude API, minta jawaban berbasis konteks

File ini dipakai oleh app.py (Streamlit UI).
"""

import os
from urllib import response
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()  # baca ANTHROPIC_API_KEY dari file .env

CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "dokumen_sekolah"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3  # jumlah chunk paling relevan yang diambil per pertanyaan

SYSTEM_PROMPT = """Kamu adalah asisten AI sekolah yang membantu siswa, orang tua, dan guru \
menjawab pertanyaan seputar sekolah berdasarkan dokumen resmi yang tersedia.

ATURAN PENTING:
1. Jawab HANYA berdasarkan konteks dokumen yang diberikan di bawah ini.
2. Jika informasi tidak ditemukan dalam konteks, katakan dengan jujur bahwa kamu tidak \
menemukan informasi tersebut di dokumen yang tersedia. JANGAN mengarang jawaban.
3. Jawab dengan bahasa yang jelas, singkat, dan ramah.
4. Jika relevan, sebutkan dari dokumen apa jawabanmu berasal (contoh: "Berdasarkan Tata Tertib Sekolah...").
"""


class RAGEngine:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.client.get_collection(COLLECTION_NAME)
        self.llm = genai.Client()  # otomatis baca GEMINI_API_KEY dari environment

    def retrieve(self, query, top_k=TOP_K):
        """Cari chunk paling relevan dari ChromaDB berdasarkan pertanyaan user."""
        query_embedding = self.embedder.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )

        chunks = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved = []
        for chunk, meta, dist in zip(chunks, metadatas, distances):
            retrieved.append({
                "text": chunk,
                "source": meta["source"],
                "similarity_score": 1 - dist  # convert distance -> similarity
            })

        return retrieved

    def generate(self, query, retrieved_chunks):
        context_text = "\n\n".join(
            f"[Sumber: {chunk['source']}]\n{chunk['text']}"
            for chunk in retrieved_chunks
        )

        user_message = f"""KONTEKS DOKUMEN:
    {context_text}

    PERTANYAAN: {query}

Jawab pertanyaan di atas HANYA berdasarkan konteks dokumen di atas."""

        response = self.llm.models.generate_content(
            model="gemini-3.5-flash",
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=500,
            ),
        )
        return response.text

    def ask(self, query):
        """Fungsi utama: retrieve lalu generate. Ini yang dipanggil dari UI."""
        retrieved_chunks = self.retrieve(query)
        answer = self.generate(query, retrieved_chunks)
        return {
            "answer": answer,
            "sources": retrieved_chunks
        }
