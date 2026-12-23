# AI Eco Vision Studio — Smart Waste Classification System

**AI Eco Vision Studio** is an offline, computer vision-based waste classification web application built for the **11th Annual Science & AI Exhibition 2027** at **Punjab Colleges, Bhara Kahu Campus**. It identifies **Plastic, Paper, Glass, Metal, and Organic** waste via live webcam or image upload and provides disposal guidance in **English and Urdu**.

**Developed By:** Mazz & Assadullah

---

## Key Features
- **Live Camera & Target Locking:** Uses OpenCV frame differencing (`cv2.absdiff`) to detect moving items above `2.5%` of the frame area and crop the target region before classification.
- **Image Upload Mode:** Supports instant classification of uploaded photos (`JPG`, `PNG`, `WEBP`, `AVIF`).
- **Offline Transfer Learning:** Extracts 1,280 visual features via frozen **MobileNetV2** and classifies items locally using **StandardScaler + Logistic Regression**.
- **Uncertainty Rejection (`< 60%` Confidence):** Flags unclear or non-waste objects as `UNKNOWN` (*"Not sure - show another angle"*) instead of risking an incorrect bin assignment.
- **Bilingual Text & English Voice:** Displays color-coded recycling bins with English and Urdu text guidance (using locally hosted offline fonts in `static/fonts/`) plus browser `SpeechSynthesis` **English voice** playback.

---

# ♻️ AI Eco Vision Studio — Smart Waste Classification System

[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-AI%20Eco%20Vision%20Dataset-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mazzconnect/ai-eco-vision-studio-dataset)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Offline Ready](https://img.shields.io/badge/Mode-100%25%20Offline-22C55E?style=for-the-badge)

**AI Eco Vision Studio** is an offline smart recycling assistant built by **Mazz & Assadullah** (Punjab Colleges, Bhara Kahu Campus — Science & AI Exhibition 2027). It identifies waste items in real time via webcam or uploaded photos and provides color-coded bin guidance with **English and Pakistani Urdu** text and voice playback.

---

## 📦 Dataset

The custom waste image dataset used to train and evaluate this model is publicly available on Kaggle:

* **Dataset Link:** [AI Eco Vision Studio Dataset on Kaggle](https://www.kaggle.com/datasets/mazzconnect/ai-eco-vision-studio-dataset)
* **Classes (5 Categories):** `Plastic`, `Paper`, `Glass`, `Metal`, and `Organic`

### Using the Dataset Locally
1. Download and extract the dataset from [Kaggle](https://www.kaggle.com/datasets/mazzconnect/ai-eco-vision-studio-dataset).
2. Place the category folders inside the `Photos/` directory:
   ```text
   waste_classifier/
   ├── Photos/
   │   ├── Glass/
   │   ├── Metal/
   │   ├── Organic/
   │   ├── Paper/
   │   └── Plastic/
   ├── app.py
   ├── train_model.py
   ├── generate_audio.py
   └── templates/
       └── index.html

### Stage 1: Initial Baseline (Reported in Presentation Slides)
- **Original Dataset:** 65 photos (5 classes × 13)
- **Training Split (80%):** 52 training photos → **312 augmented samples** (6 variants: original, mirror, zoom, brighter, darker, contrast)
- **Unseen Test Split (20%):** 13 unseen test photos (separated before augmentation)
- **Unseen Test Accuracy:** **100%** (`13 / 13` correct; precision, recall, and F1-score = `1.00`)

| Actual \ Predicted | Plastic | Paper | Glass | Metal | Organic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plastic** | **3** | 0 | 0 | 0 | 0 |
| **Paper** | 0 | **2** | 0 | 0 | 0 |
| **Glass** | 0 | 0 | **3** | 0 | 0 |
| **Metal** | 0 | 0 | 0 | **3** | 0 |
| **Organic** | 0 | 0 | 0 | 0 | **2** |

### Stage 2: Expanded Repository Dataset (Current `Photos/` & `eco_vision_model.pkl`)
- **Expanded Dataset:** **365 images** (**73 per class** across `plastic`, `paper`, `glass`, `metal`, and `organic`)
- **Training Split (80%):** 292 original images → **1,752 augmented samples**
- **Unseen Test Split (20%):** 73 unseen test images
- **Unseen Test Accuracy:** **89.04%** (`65 / 73` correct; macro F1-score = `0.89`)

| Actual \ Predicted | Plastic | Paper | Glass | Metal | Organic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plastic** | **10** | 2 | 3 | 0 | 0 |
| **Paper** | 1 | **13** | 0 | 0 | 0 |
| **Glass** | 0 | 0 | **14** | 1 | 0 |
| **Metal** | 0 | 0 | 1 | **14** | 0 |
| **Organic** | 0 | 0 | 0 | 0 | **14** |

---

## Installation & Offline Setup

1. **Install Dependencies:**
   
```bash
   pip install -r requirements.txt