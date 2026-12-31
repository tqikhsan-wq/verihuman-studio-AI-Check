# VeriHuman Studio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Offline](https://img.shields.io/badge/Mode-100%25%20Lokal%20%2F%20Offline-059669)
![Language](https://img.shields.io/badge/Bahasa-Indonesia%20%26%20English-2563EB)

Aplikasi web untuk mengecek **berapa persen sebuah teks terindikasi buatan AI** dan **berapa persen tulisan manusia (Human)** — lengkap dengan highlight per kalimat dan fitur **Generate Bahasa Human** yang berjalan **100% lokal di perangkat Anda** tanpa API key.

![Tampilan VeriHuman Studio](docs/preview.jpg)

---

## Fitur Utama

- **Skor % AI vs % Human** — Menampilkan persentase indikasi AI dan tulisan manusia beserta status penilaian (*Dominan Bahasa AI*, *Campuran*, atau *Dominan Tulisan Manusia*).
- **Highlight Warna Per Kalimat** — Setiap kalimat ditandai warna secara otomatis (**Merah** = AI, **Kuning** = Campuran, **Hijau** = Human, **Netral** = Judul/Referensi). Klik kalimat mana pun untuk melihat detail skornya.
- **Mendukung Bahasa Indonesia & Inggris** — Bahasa teks terdeteksi otomatis tanpa perlu diatur manual.
- **Upload Dokumen Langsung** — Bisa *drag & drop* atau upload file `.pdf`, `.docx`, `.txt`, `.md`, dan `.csv` (maks. 15 MB). *(Untuk `.doc` lama, simpan dulu sebagai `.docx` di Word.)*
- **Analisis Perplexity, Burstiness & GLTR** — Menjelaskan alasan di balik skor secara mudah dipahami, bukan sekadar angka.
- **Humanizer Offline** — Menulis ulang teks agar lebih natural dengan 3 pilihan gaya bahasa: **Natural**, **Akademik**, dan **Santai**, lengkap dengan perbandingan skor **Sebelum → Sesudah**.
- **Tema Terang & Gelap** — Antarmuka modern yang nyaman dipakai di mode putih (terang) maupun gelap.
- **Privasi Aman** — Semua proses berjalan di komputer sendiri. Dokumen Anda tidak dikirim ke server pihak ketiga.

---

## Cara Menjalankan

### 1. Siapkan Library Python
Pastikan **Python 3.10+** sudah terpasang, lalu jalankan perintah ini di folder proyek:

```bash
pip install fastapi uvicorn python-multipart pypdf python-docx numpy scipy joblib scikit-learn lightgbm polars requests
```

> **Opsional (untuk akurasi neural & model lokal lebih lengkap):**
> ```bash
> pip install torch transformers llama-cpp-python huggingface-hub
> ```

### 2. Unduh Model Neural Lokal (Opsional, Direkomendasikan)
Tanpa file ini aplikasi tetap bisa jalan dengan model Parquet yang sudah ada di folder `models/`. Jika ingin mengaktifkan forensik neural lokal (**Fast-DetectGPT & GLTR**), unduh model `Qwen2.5-0.5B-Instruct` (~469 MB):

```bash
python scripts/download_local_llm.py "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf" "qwen2.5-0.5b-instruct-q4_k_m.gguf"
```

*(Anda juga bisa menggantinya dengan varian `1.5B` atau `3B` GGUF jika ingin rewriting LLM generatif yang lebih besar.)*

### 3. Jalankan Aplikasi
- **Windows (Paling Mudah):** Klik dua kali file `run.bat`.
- **Terminal / PowerShell:**
  ```bash
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```

Setelah muncul pesan `Uvicorn running on http://127.0.0.1:8000`, buka alamat tersebut di browser.

> Jika saat pertama membuka browser muncul pesan belum terhubung, tunggu 3–5 detik lalu **refresh** halaman.

---

## Cara Menggunakan

1. **Masukkan teks** ke editor di sebelah kiri, klik salah satu tombol **Coba cepat**, atau **upload file** `.pdf` / `.docx` / `.txt`.
2. Klik **Cek Skor AI & Human** (atau tekan `Ctrl + Enter`).
3. Lihat hasil persentase AI vs Human, grafik **Perplexity / Burstiness / GLTR**, dan klik kalimat berwarna pada mode **Highlight Kalimat** untuk melihat detailnya.
4. *(Opsional)* Buka tab **Humanizer**, pilih gaya bahasa (*Natural*, *Akademik*, atau *Santai*), lalu klik **Generate Bahasa Human Sekarang** untuk membandingkan skor Sebelum → Sesudah.

---

## Bagaimana Cara Kerjanya?

Aplikasi menggabungkan beberapa sinyal agar hasil deteksi lebih seimbang dan tidak mudah salah tuduh pada tulisan formal manusia:

1. **Model Ensemble dari 1,39 Juta Baris Dataset Parquet** — Menggabungkan analisis pola kata (TF-IDF Word N-Gram), pola karakter (Char LinearSVC), serta fitur gaya bahasa & variasi kalimat (*stylometric* LightGBM).
2. **Forensik Peluang Kata (Fast-DetectGPT & GLTR)** — Mengecek seberapa mudah urutan kata ditebak oleh model bahasa lokal (`Qwen2.5` & `distilgpt2`).
3. **Pemisahan Struktur Dokumen** — Judul bab (`BAB I`, `1.1 Latar Belakang`) dan daftar pustaka otomatis dikecualikan agar tidak mengacaukan perhitungan skor isi.

### Performa Model Deteksi (`models/training_metrics.json`)

Diukur pada **24.000 dokumen uji** terpisah (di luar data latih):

| Metrik | Skor |
| :--- | :---: |
| ROC-AUC | **98,86%** |
| Akurasi | **94,67%** |
| Precision | **93,71%** |
| Recall | **95,69%** |
| F1-Score | **94,69%** |
| Universal Burstiness LightGBM (ROC-AUC) | **95,47%** |

> **Catatan:** Skor deteksi AI bersifat **indikatif** (bukan bukti mutlak). Gunakan sebagai alat bantu evaluasi, bukan satu-satunya dasar penilaian.

---

## Endpoint API

Backend menyediakan REST API yang bisa dicek dokumentasi interaktifnya di `http://127.0.0.1:8000/docs`:

| Method | Endpoint | Fungsi |
| :---: | :--- | :--- |
| `GET` | `/api/status` | Cek status model deteksi & humanizer |
| `GET` | `/api/samples` | Ambil daftar teks contoh bawaan |
| `POST` | `/api/detect` | Analisis persentase AI vs Human dari teks JSON |
| `POST` | `/api/upload` | Ekstrak teks dari file `.pdf`/`.docx`/`.txt` & langsung analisis |
| `POST` | `/api/humanize` | Tulis ulang teks menjadi gaya bahasa human secara offline |

---

## Struktur Folder

```text
document_cek_ai/
├── app/
│   ├── main.py              # Server FastAPI & routing API
│   ├── detector.py          # Mesin utama deteksi AI vs Human & highlight kalimat
│   ├── neural_scorer.py     # Fast-DetectGPT curvature & GLTR via Qwen2.5 GGUF
│   ├── perplexity.py        # Perhitungan perplexity (Qwen2.5, distilgpt2, fallback)
│   ├── humanizer.py         # Mesin offline Humanizer (Indonesia & Inggris)
│   ├── doc_parser.py        # Ekstraksi teks dari PDF, DOCX, TXT, MD, CSV
│   └── text_utils.py        # Pembersihan teks, deteksi bahasa & fitur stylometric
├── static/
│   ├── index.html           # Tampilan utama web
│   ├── styles.css           # Styling modern tema terang & gelap
│   └── app.js               # Logika interaksi frontend
├── models/
│   ├── detector_bundle.joblib   # Model ensemble terlatih (~5,8 MB)
│   └── training_metrics.json    # Ringkasan metrik evaluasi pelatihan
├── scripts/
│   ├── train_detector.py        # Skrip melatih ulang model dari dataset Parquet
│   ├── download_local_llm.py    # Unduh model LLM lokal GGUF
│   └── download_neural_models.py
├── tests/
│   ├── test_pipeline.py
│   ├── test_accuracy_benchmark.py
│   └── test_upload.py
├── docs/
│   └── preview.jpg          # Screenshot tampilan aplikasi
├── run.bat                  # Shortcut jalankan aplikasi di Windows
└── README.md
```

---

## Menjalankan Pengujian

```bash
python tests/test_pipeline.py
python tests/test_upload.py
python tests/test_accuracy_benchmark.py
```

---

## Catatan Upload ke GitHub

GitHub membatasi ukuran maksimal **100 MB per file**. File `.gitignore` sudah disiapkan agar file berukuran besar **tidak ikut ter-upload**:

- `*.parquet` (~1,9 GB — dataset mentah)
- `models/*.gguf` (~469 MB — model LLM lokal, bisa diunduh lewat `scripts/download_local_llm.py`)
- `__pycache__/`, cache lokal, dan file sementara (`.part`)

File model utama `models/detector_bundle.joblib` (~5,8 MB) **tetap ikut ter-upload** sehingga orang yang melakukan `git clone` bisa langsung menjalankan aplikasi.
