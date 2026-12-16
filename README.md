# GABUT — Gesture Analysis & Bounding-box Unified Tracker

Proyek Tugas Akhir Mata Kuliah Deep Learning untuk deteksi *gesture* tangan komunikasi operasional dan darurat secara *real-time* menggunakan **YOLOv8** yang terintegrasi ke sistem multi-platform (Web dan Desktop).

## Deskripsi
GABUT mendeteksi 8 kelas isyarat tangan operasional dan darurat secara *real-time* untuk membantu komunikasi visual di lingkungan kerja bising atau situasi darurat. Proyek ini membandingkan performa dua arsitektur (**YOLOv8n** vs **YOLOv8s**) serta mengoptimalkan model terbaik ke format **ONNX** (`imgsz=416`) agar inferensi berjalan ringan dan lancar pada antarmuka Web maupun Desktop.

### Kelas yang Dideteksi (`nc: 8`)
`Help Me` · `Level 1` · `Level 2` · `Level 3` · `Level 4` · `Level 5` · `Operating As Expected` · `Turn-Down Operation`

### Dataset & Lisensi
- **Sumber:** Roboflow Universe — [mask-ppe1/hand-gesture-j3usj (v2)](https://universe.roboflow.com/mask-ppe1/hand-gesture-j3usj/dataset/2)
- **Lisensi:** CC BY 4.0
- Dataset mentah tidak diunggah ke repositori ini; gunakan skrip unduhan API di *notebook* `01_eda_audit_dataset.ipynb` atau unduh langsung dari tautan Roboflow di atas.

## Struktur Folder
```text
gabut/
├── api/            # Backend inferensi (FastAPI + ONNX Runtime: REST & WebSocket)
├── config/         # Konfigurasi hyperparameter eksperimen (YAML)
├── dataset/        # Informasi sumber dataset & data.yaml
├── docs/           # Grafik evaluasi, template laporan akhir, panduan studi literatur
├── models/         # Artefak model terlatih (.pt dan .onnx)
├── notebooks/      # Notebook Colab (EDA & cek leakage, training pembanding, export ONNX)
├── web/            # Platform 1: Web App (React + Vite + TypeScript + Tailwind CSS)
├── desktop/        # Platform 2: Desktop Client (Python + OpenCV)
├── requirements.txt
├── .gitignore
└── README.md
```
## Dependensi Utama
- Training & Eksperimen: Python 3.10+, ultralytics, roboflow, pyyaml, matplotlib, onnxruntime

- Backend API (api/): fastapi, uvicorn, onnxruntime, opencv-python-headless, numpy, python-multipart

- Web Client (web/): Node.js 18+, React, Vite, TypeScript, Tailwind CSS

- Desktop Client (desktop/): opencv-python, requests, websockets

## Langkah Instalasi
### 1. Clone Repositori
```bash
git clone https://github.com/fazategarb/gabut.git
cd gabut
```
### 2. Setup Environment Python (`.venv` di root)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```
*(Alternatif terpisah: instal `api/requirements.txt` untuk backend dan `desktop/requirements.txt` untuk klien desktop.)*

### 3. Setup Web Client (`web/`)
```bash
cd web
npm install
```

## Cara Menjalankan Sistem (Multi-Platform)
Pastikan model hasil ekspor Colab telah ditempatkan di `models/yolov8n_best.onnx` (atau atur variabel lingkungan `MODEL_PATH`). Jalankan ketiga komponen berikut pada terminal terpisah:

### 1. Jalankan Backend API (Terminal 1):
```bash
cd api
../.venv/Scripts/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Endpoint yang tersedia:
- `GET /health` — status server dan kesiapan model ONNX
- `POST /predict` — inferensi gambar statis (`multipart/form-data`)
- `WS /ws/predict` — streaming inferensi frame webcam secara *real-time*

### 2. Jalankan Web Client (Terminal 2):
```bash
cd web
npm run dev
```
Akses antarmuka web melalui alamat lokal yang muncul (default `http://localhost:5173`).

### 3. Jalankan Desktop Client (Terminal 3):
```bash
cd desktop
../.venv/Scripts/python webcam_app.py
```
*(Untuk uji gambar statis tanpa kamera fisik: `../.venv/Scripts/python webcam_app.py --image path/ke/gambar.jpg`)*

## Contoh Penggunaan
- Melalui Web Client: Buka browser, pilih mode Webcam Live atau Unggah Gambar, lalu arahkan isyarat tangan ke kamera. Hasil bounding box, label kelas, tingkat confidence, dan peringatan status (misal alert darurat untuk kelas Help Me) akan tampil otomatis.

- Melalui Desktop Client: Jalankan webcam_app.py untuk membuka jendela kamera OpenCV lokal yang mengirimkan frame ke server api/ secara real-time dan menampilkan hasil deteksi beserta FPS di layar.

- Melalui Endpoint API Langsung:

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@contoh_gesture.jpg"
```
## Reproduksi Eksperimen (Google Colab)
1. Buka `notebooks/01_eda_audit_dataset.ipynb` untuk mengunduh/memuat dataset, mengaudit distribusi kelas, serta mendeteksi dan memitigasi potensi *data leakage* antar split.

2. Buka `notebooks/02_train_yolov8n_vs_yolov8s.ipynb` (aktifkan GPU T4) untuk melatih model `config/baseline_yolov8n.yaml` dan `config/compare_yolov8s.yaml` serta mengevaluasinya pada *test set*.

3. Buka `notebooks/03_export_benchmark_onnx.ipynb` untuk mengekspor `best.pt` menjadi `models/yolov8n_best.onnx` dan menguji perbandingan latensi inferensi PyTorch vs ONNX.

> **Catatan Batasan Sistem:** Sistem ini dikembangkan untuk keperluan riset dan tugas akhir mata kuliah Deep Learning; belum divalidasi untuk penggunaan keselamatan kritis, klinis, atau komersial.