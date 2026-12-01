# SomaT_ML — Microservice Inferensi AI Daun Tomat

Microservice berbasis **FastAPI** dan **PyTorch** yang mengimplementasikan pipeline inferensi selektif dan deteksi *Out-of-Distribution* (OOD) untuk diagnosis penyakit daun tomat, sesuai dengan spesifikasi naskah riset:
> *"Region-Level Reliability Gating for Tomato Leaf Disease Diagnosis Using YOLOv8n, ResNet9, and Deep k-NN Out-of-Distribution Detection"*.

---

## Struktur Direktori

```text
SomaT_ML/
├── assets/                             # Artefak model biner, bank referensi & konfigurasi
│   ├── yolo_best.pt                    # Detektor lesi YOLOv8n (PlantTom 4 kelas)
│   ├── region_resnet9.pth              # ResNet9 Classifier region (4 kelas)
│   ├── whole_resnet9.pth               # ResNet9 Classifier whole-image (5 kelas inc. Healthy)
│   ├── region_reference_features.npy   # Matriks fitur referensi DeepKNN region (2.894 x 512)
│   ├── region_reference_labels.npy     # Label kelas fitur referensi region
│   ├── region_reference_metadata.json  # Metadata referensi region
│   ├── whole_reference_features.npy    # Matriks fitur referensi DeepKNN whole (6.448 x 512)
│   ├── final_pipeline_config.json      # Konfigurasi pipeline utama (Quality gate, IACE, YOLO)
│   ├── region_reliability_config.json  # Konfigurasi threshold DeepKNN region (-0.3032350807)
│   ├── whole_deepknn_config.json       # Konfigurasi threshold DeepKNN whole (-0.2797076696)
│   ├── region_resnet9_config.json      # Konfigurasi arsitektur ResNet9 region
│   ├── whole_class_names.json          # Mapping nama 5 kelas whole-image
│   └── fase12_final_drive_asset_audit.json
├── config/                             # Modul konfigurasi server (HOST, PORT, DEVICE)
├── controller/                         # Controller FastAPI (health, inferensi, dan penjelasan)
├── pkg/
│   └── pipeline/
│       └── tomato_pipeline.py          # Engine inti pipeline (YOLOv8, ResNet9, DeepKNN, IACE, Grad-CAM)
├── routes/                             # Definisi routing API (/predict, /explain-region, /health)
├── scripts/
│   └── update_manifest.py              # Utilitas rekalkulasi SHA-256 runtime_manifest.json
├── main.py                             # Server entrypoint FastAPI (Uvicorn)
├── runtime_manifest.json               # Manifest checksum SHA-256 integritas aset & modul
└── requirements.txt                    # Dependensi Python
```

---

## Pipeline Inferensi

```mermaid
flowchart TD
    Input["POST /predict: unggah foto"] --> Plant{"Foto lolos pemeriksaan ciri tanaman?"}
    Plant -->|Tidak| Rejected["REJECTED_NON_PLANT"]
    Plant -->|Ya| YOLO["YOLOv8n: deteksi wilayah lesi"]
    YOLO --> Boxes{"Ada kotak deteksi?"}

    Boxes -->|Ya: BOX| Crop["Potong tiap wilayah beserta konteksnya"]
    Crop --> Quality{"Kualitas crop PASS atau REVIEW?"}
    Quality -->|Tidak| LowQuality["LOW_QUALITY: perlu ditinjau"]
    Quality -->|Ya| RegionModel["IACE dan ResNet9 wilayah: 4 kelas"]
    RegionModel --> RegionSupport["Deep k-NN dan perbandingan kelas YOLO dengan ResNet9"]
    RegionSupport --> RegionDecision["Terima diagnosis wilayah atau tandai untuk ditinjau"]
    LowQuality --> Summary["Ringkas hasil wilayah: ambil diagnosis diterima yang paling sering muncul, jika ada"]
    RegionDecision --> Summary

    Boxes -->|Tidak: NO_BOX| WholeModel["IACE dan ResNet9 seluruh gambar: 5 kelas"]
    WholeModel --> WholeSupport{"Skor Deep k-NN memenuhi ambang?"}
    WholeSupport -->|Ya| Known["KNOWN: terima diagnosis seluruh gambar"]
    WholeSupport -->|Tidak| Unknown["UNKNOWN: tanpa diagnosis akhir"]

    Rejected --> Response["Respons JSON"]
    Summary --> Response
    Known --> Response
    Unknown --> Response
    Summary -.-> GradCAM["Grad-CAM opsional: wilayah pertama atau seluruh gambar"]
    Known -.-> GradCAM
    GradCAM --> Response
```

1. **Pemeriksaan awal dan deteksi:** `POST /predict` mendekode foto dan menyaring citra yang tidak memenuhi pemeriksaan ciri tanaman. Foto yang lolos diproses YOLOv8n untuk mencari wilayah lesi.
2. **Jika ada kotak deteksi (`BOX`):** Setiap wilayah dipotong dengan margin adaptif. Ukuran, ketajaman, dan kontras menentukan kelayakan crop. Crop yang layak diproses dengan IACE (CLAHE dan koreksi gamma adaptif), lalu diklasifikasikan oleh ResNet9 ke salah satu dari empat kelas penyakit.
3. **Keputusan per wilayah:** Deep k-NN mengukur kedekatan fitur ResNet9 dengan data referensi. Diagnosis wilayah diterima jika skornya memenuhi ambang dan kelas YOLOv8n cocok dengan kelas ResNet9. Wilayah lainnya ditandai untuk ditinjau.
4. **Jika tidak ada kotak deteksi (`NO_BOX`):** Seluruh gambar diproses dengan IACE dan ResNet9 lima kelas (empat penyakit dan satu sehat). Deep k-NN menentukan apakah prediksi diterima (`KNOWN`) atau tidak cukup didukung (`UNKNOWN`).
5. **Visualisasi Grad-CAM:** Peta panas menyorot area yang berkontribusi pada prediksi ResNet9. Layanan mencoba menyertakannya untuk wilayah pertama jika dapat diklasifikasikan, atau untuk seluruh gambar jika hasilnya `KNOWN`. Grad-CAM wilayah lain dapat diminta lewat `POST /explain-region`.

Ambang deteksi YOLO dan parameter IACE serta Deep k-NN tersedia di [`assets/final_pipeline_config.json`](assets/final_pipeline_config.json).

---

## Cara Menjalankan

### 1. Persiapan Lingkungan
Gunakan virtual environment Python (disarankan Python 3.10 atau 3.11):

```powershell
cd SomaT_ML
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Menjalankan Server
```powershell
python main.py
```
Server akan aktif di `http://0.0.0.0:8001`.

### 3. Verifikasi & Integritas
Jika terdapat perubahan aset atau modul pipeline, jalankan pembaruan manifest:
```powershell
python scripts/update_manifest.py
```

---

## Daftar Endpoint API

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `POST` | `/predict` | Menerima citra multipart pada field `file` dan mengembalikan hasil inferensi |
| `POST` | `/explain-region` | Menerima `file` dan `region_number` (mulai dari 1) untuk membuat Grad-CAM wilayah |
| `GET` | `/` atau `/health` | Pengecekan status ketersediaan model dan threshold runtime |
| `GET` | `/docs` | Dokumentasi interaktif OpenAPI Swagger UI |
