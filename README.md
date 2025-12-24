# 🛠️ **CorrosionGuard**
### AI-Based Engineering Inspection Dashboard for Corrosion Detection & Remaining Life Prediction

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Pandas](https://img.shields.io/badge/Data-Pandas%20%7C%20NumPy-lightgrey?logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-success?logo=xgboost)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen)
![CatBoost](https://img.shields.io/badge/Model-CatBoost-blue)
![RandomForest](https://img.shields.io/badge/Model-RandomForest-darkgreen)
![DeepLearning](https://img.shields.io/badge/Deep%20Learning-PyTorch-red?logo=pytorch)
![ComputerVision](https://img.shields.io/badge/Computer%20Vision-YOLOv8-black)
![EDA](https://img.shields.io/badge/Process-EDA%20%7C%20Feature%20Engineering-purple)
![MLOps](https://img.shields.io/badge/Workflow-End--to--End%20ML-blueviolet)
![Status](https://img.shields.io/badge/Status-Final%20Project-success)

> 🚀 “An end-to-end AI system for industrial corrosion inspection combining Computer Vision, Machine Learning, and an interactive engineering dashboard.”

</div>

---

## **🌟 Overview**

**CorrosionGuard** adalah aplikasi berbasis **Artificial Intelligence** yang dirancang untuk membantu proses **inspeksi korosi pada pipa dan peralatan industri** hanya dengan **menggunakan foto**.

Aplikasi ini mampu:
- 🔍 Mendeteksi area korosi dari gambar menggunakan **YOLOv8 Segmentation**
- 📐 Menghitung **persentase area korosi**
- ⚠️ Mengklasifikasikan tingkat keparahan (**Severity**)
- ⏳ Memprediksi **Remaining Life (umur sisa pipa)** dalam tahun
- 🛠️ Memberikan **rekomendasi engineering otomatis**
- 💬 Menyediakan **Chat Assistant berbasis LLM (Ollama)** untuk konsultasi inspeksi

🎯 **Target utama:** membantu engineer membuat keputusan inspeksi yang **lebih objektif, cepat, dan berbasis data**.

---

## **🎯 Tujuan Proyek**

1. Mengidentifikasi **masalah nyata di industri** yang dapat diselesaikan dengan AI.
2. Membangun sistem **Computer Vision** untuk deteksi korosi.
3. Mengembangkan model **Machine Learning** untuk prediksi umur sisa pipa.
4. Menggabungkan **CV + Tabular ML** dalam satu sistem terpadu.
5. Mendeploy sistem dalam bentuk **dashboard interaktif (Streamlit)**.
6. Menyediakan **AI Chat Assistant** untuk membantu user memahami hasil inspeksi.

---

## **🧱 Struktur Folder Proyek**
```bash
CORROSIONGUARD/
│
├── api/
│   └── main.py                 # Backend API (inference & logic)
│
├── app/
│   ├── streamlit_app.py        # Streamlit Dashboard
│   └── ollama_client.py        # LLM Chat Assistant
│
├── data/
│   └── corrosion_inspection_data.csv
│
├── models/
│   ├── yolov8/                 # CV model weights
│   └── tabular_models/         # XGBoost, CatBoost, etc
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_training_yolov8.ipynb
│   └── 03_corrosionguard_all_in_one.ipynb
│
├── src/
│   ├── preprocessing/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   └── utils/
│
├── outputs/
│   └── predictions & visualizations
│
├── requirements.txt
├── .env
└── README.md
```

---

## 🧠 System Architecture

CorrosionGuard terdiri dari **dua model AI utama** yang saling terintegrasi:

### 1️⃣ Computer Vision Model
**YOLOv8 Segmentation**

**Fungsi:**
- Mendeteksi area korosi
- Menghasilkan mask area karat
- Menghitung **Corrosion Area (%)**

---

### 2️⃣ Machine Learning Model (Tabular)
**Model terbaik:** XGBoost & CatBoost

**Fungsi:**
- Mengklasifikasikan **Severity**
- Memprediksi **Remaining Life (years)**

📌 Output dari YOLO (**corrosion area %**) digunakan sebagai **fitur tambahan** pada model tabular.

---

## 📊 Dataset

### 🔹 Image Dataset (Computer Vision)

- Total images: **455**
- Train: **396**
- Validation: **37**
- Test: **22**
- Annotation: **Polygon segmentation**
- Class: **corrosion**

**Data cleaning dilakukan untuk:**
- Menghapus label kosong
- Menghapus gambar tanpa anotasi
- Menstandarkan format YOLOv8

---

### 🔹 Tabular Dataset (Inspection Data)

- Total rows: **550**

**Fitur utama:**
- corrosion_area_percent  
- pit_depth_mm  
- wall_thickness_mm  
- corrosion_rate_mm_per_year  
- temperature_C  
- humidity_percent  
- environment  

**Target:**
- severity  
- remaining_life_years  

Dataset ini merepresentasikan **log inspeksi teknik** yang umum digunakan dalam **Remaining Life Assessment (RLA)**.

---

## 🧪 Model Training & Evaluation

### 🔍 Computer Vision (YOLOv8)

- Task: **Segmentation**
- Epochs: **50**

**Performance:**
- mAP50: **0.78**
- mAP50–95: **0.61**

Model mampu mendeteksi area karat secara konsisten pada berbagai kondisi pencahayaan.

---

### 📈 Machine Learning (Tabular)

**Model yang diuji:**
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Tabular Neural Network (MLP)

📌 Model neural network digunakan sebagai pembanding, namun **tree-based models memberikan performa terbaik** pada data tabular inspeksi.

---

## 🖥️ Streamlit Dashboard

**Fitur utama dashboard:**
- 📤 Upload gambar pipa
- 🎨 Visualisasi hasil segmentasi
- 📊 Output numerik:
  - Corrosion Area (%)
  - Severity
  - Remaining Life (years)
- 🛠️ Rekomendasi engineering otomatis
- 💬 Chat Assistant AI (Ollama)

Dashboard dirancang agar:
- Mudah digunakan oleh **non-technical user**
- Tetap informatif bagi **engineer profesional**

---

## 🤖 Chat Assistant (LLM – Ollama)

CorrosionGuard dilengkapi **LLM Chat Assistant lokal** menggunakan **Ollama**.

**Fungsi:**
- Menjelaskan hasil inspeksi
- Menjawab pertanyaan user
- Memberikan insight engineering berbasis hasil model

**Contoh pertanyaan:**
- “Kenapa severity saya sedang?”
- “Apakah pipa ini masih aman?”
- “Apa rekomendasi maintenance-nya?”

---

## ⚙️ Teknologi yang Digunakan

| Komponen           | Teknologi                         |
|-------------------|----------------------------------|
| Computer Vision   | YOLOv8 (Ultralytics)              |
| Machine Learning  | XGBoost, CatBoost, LightGBM       |
| Deep Learning     | PyTorch                           |
| Dashboard         | Streamlit                         |
| LLM               | Ollama                            |
| Data Processing   | Pandas, NumPy                     |
| Visualization     | Matplotlib                        |
| Deployment        | Local API + Streamlit             |

---

## 🚀 Cara Menjalankan Proyek

```bash
git clone https://github.com/mhdfarhanali/CorrosionGuard.git
cd CorrosionGuard

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
📌 Pastikan **Ollama sudah terinstall** untuk menggunakan fitur Chat Assistant.

--- 
## **🧭 Hasil & Kesimpulan**

✅ Berhasil menggabungkan **Computer Vision + Machine Learning**

✅ Inspeksi menjadi lebih **objektif dan kuantitatif**

✅ Sistem dapat digunakan tanpa alat inspeksi mahal

✅ Relevan sebagai solusi **Predictive Maintenance berbasis AI**

---

#### 👨‍💻 Dibuat oleh

##### Muhammad Farhan Ali
##### 🎓 Electrical Engineering → AI/ML Engineer Journey

[![linkedin](https://img.shields.io/badge/linkedin-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mhdfarhanali)
