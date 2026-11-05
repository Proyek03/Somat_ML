# SomaT_ML — Microservice Inferensi AI Daun Tomat

Microservice Python berbasis **FastAPI** yang menjalankan pipeline inferensi selektif dan deteksi Out-of-Distribution (OOD) untuk diagnosis penyakit daun tomat, sesuai dengan naskah riset:
> *"Region-Level Reliability Gating for Tomato Leaf Disease Diagnosis Using YOLOv8n, ResNet9, and Deep k-NN Out-of-Distribution Detection"*.

---

## 1. Struktur Direktori

```text
SomaT_ML/
├── assets/                             # Seluruh artefak biner & konfigurasi resmi
│   ├── yolo_best.pt                    # Detektor lesi YOLOv8n (PlantTom 4 kelas)
│   ├── region_resnet9.pth              # ResNet9 Classifier region (4 kelas)
│   ├── whole_resnet9.pth               # ResNet9 Classifier whole-image (5 kelas inc. Healthy)
│   ├── region_reference_features.npy   # Matriks fitur referensi DeepKNN region (3.600 x 512)
│   ├── region_reference_labels.npy     # Label kelas fitur referensi region
│   ├── region_reference_metadata.json  # Metadata referensi region
│   ├── whole_reference_features.npy    # Matriks fitur referensi DeepKNN whole (9.281 x 512)
│   ├── final_pipeline_config.json      # Konfigurasi pipeline utama (Quality gate, IACE, YOLO)
│   ├── region_reliability_config.json  # Threshold DeepKNN region (-0.261429816)
│   ├── whole_deepknn_config.json       # Threshold DeepKNN whole (-0.2985414266)
│   ├── region_resnet9_config.json      # Konfigurasi arsitektur ResNet9 region
│   ├── whole_class_names.json          # Mapping 5 nama kelas whole-image
│   └── fase12_final_drive_asset_audit.json
├── static/                             # Direktori untuk file statis / visualisasi sementara
├── tomato_pipeline.py                  # Engine utama pipeline (Class TomatoDiseasePipeline)
├── main.py                             # API Server FastAPI (POST /predict)
├── runtime_manifest.json               # Checksum SHA-256 verifikasi integritas
├── requirements.txt                    # Dependensi Python yang dibutuhkan
├── app_streamlit_reference.py          # Referensi skrip antarmuka Streamlit (Fase 13.10B-v2)
└── README.md                           # Dokumentasi teknis
```

---

## 2. Spesifikasi Pipeline

* **Branch BOX (Lesi Terdeteksi)**:
  `YOLOv8n` ➔ `Adaptive Context Crop` ➔ `Quality Gate (Laplacian Variance)` ➔ `IACE (CLAHE + Gamma)` ➔ `ResNet9` ➔ `DeepKNN (k=50, τr = -0.2614)` ➔ `YOLO-ResNet Agreement Check`.
* **Branch NO_BOX (Fallback)**:
  `Whole Image` ➔ `IACE` ➔ `ResNet9 (5 Kelas)` ➔ `DeepKNN OOD (k=50, τw = -0.2985)`.
* **Explainability**:
  Grad-CAM di-generate pada layer `res2` ResNet9 untuk setiap keputusan yang berstatus valid/diterima.

---

## 3. Cara Menjalankan Microservice

```bash
# 1. Pastikan dependensi terpasang
pip install -r requirements.txt

# 2. Jalankan server FastAPI pada port 8001
uvicorn main:app --port 8001 --reload
```
