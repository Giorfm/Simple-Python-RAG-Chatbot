# 🎓 Chatbot Dokumen Sekolah (RAG)

Chatbot AI yang menjawab pertanyaan seputar sekolah (tata tertib, PPDB, OSIS, ekstrakurikuler, akademik) **berdasarkan dokumen yang tersedia**, bukan mengarang jawaban. Dibangun dengan teknik **Retrieval-Augmented Generation (RAG)**.

![Demo](screenshots/demo.png)
<!-- Ganti dengan screenshot aplikasi kamu. Lebih bagus lagi kalau pakai GIF demo. -->

## Latar Belakang

Informasi sekolah biasanya tersebar di banyak dokumen, sehingga siswa dan orang tua sering bertanya hal yang sama berulang kali. Project ini mencoba menjawab masalah itu: pengguna cukup bertanya dalam bahasa natural, dan sistem mencari jawabannya langsung dari dokumen sekolah beserta sumbernya.

> **Catatan:** Dokumen yang dipakai di repo ini adalah **data dummy** buatan sendiri untuk keperluan demo. Sistem dirancang agar bisa langsung dipakai dengan dokumen asli cukup dengan menaruh file di folder `documents/`.

## Cara Kerja

```
Pertanyaan user
      ↓
[1] Diubah jadi embedding vector (sentence-transformers, jalan lokal)
      ↓
[2] Dicari 3 chunk dokumen paling mirip di ChromaDB (cosine similarity)
      ↓
[3] Chunk + pertanyaan dikirim ke Gemini API
      ↓
[4] Gemini menjawab HANYA berdasarkan chunk tersebut
      ↓
Jawaban + sumber dokumen ditampilkan
```

Model LLM **tidak dilatih ulang**. Sistem bekerja dengan mencarikan konteks yang relevan lalu memberikannya ke model lewat prompt.

## Tech Stack

| Komponen | Teknologi |
|---|---|
| Bahasa | Python |
| Embedding | `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Vector database | ChromaDB |
| LLM | Google Gemini API |
| Antarmuka | Streamlit |

## Fitur

- Tanya jawab dalam Bahasa Indonesia
- Menampilkan **sumber dokumen** dan skor kemiripan untuk setiap jawaban
- Menolak menjawab (tidak mengarang) jika informasi tidak ada di dokumen
- Riwayat percakapan dalam satu sesi
- Mudah menambah dokumen baru

## Struktur Project

```
├── documents/          # Dokumen sumber (.txt)
├── ingest.py           # Chunking + embedding + simpan ke ChromaDB
├── rag_engine.py       # Logic retrieval dan generation
├── app.py              # Antarmuka Streamlit
├── requirements.txt
├── .env.example        # Template API key
└── README.md
```

## Cara Menjalankan

```bash
# 1. Clone repo
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO

# 2. (Disarankan) buat virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup API key (dapatkan gratis di https://aistudio.google.com)
cp .env.example .env
# lalu isi GEMINI_API_KEY di file .env

# 5. Bangun vector database dari dokumen
python ingest.py

# 6. Jalankan aplikasi
streamlit run app.py
```

## Contoh Pertanyaan

- "Apa saja jalur pendaftaran PPDB?"
- "Kapan jadwal ekskul IT dan Robotika?"
- "Apa sanksi kalau bolos sekolah?"
- "Berapa KKM mata pelajaran wajib?"

## Evaluasi

<!-- Isi bagian ini setelah kamu menguji sistem. Contoh format: -->

| Metrik | Hasil |
|---|---|
| Jumlah pertanyaan uji | _isi_ |
| Retrieval benar (sumber tepat masuk top-3) | _isi_ % |
| Pertanyaan di luar dokumen ditolak dengan benar | _isi_ % |

## Keterbatasan

- Dokumen saat ini hanya format `.txt` dan berupa data dummy
- Chunking berbasis jumlah karakter, belum mempertimbangkan struktur bab/paragraf
- Belum ada memori percakapan antar pertanyaan (setiap pertanyaan dijawab independen)

## Rencana Pengembangan

- [ ] Dukungan PDF dan DOCX (dengan nomor halaman di sitasi)
- [ ] Chunking berbasis struktur dokumen
- [ ] Evaluasi retrieval yang lebih sistematis
- [ ] Deploy ke Streamlit Community Cloud

## Pembuat

Dibuat oleh **Gio** sebagai bagian dari portofolio AI.
