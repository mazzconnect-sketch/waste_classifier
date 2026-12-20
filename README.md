# AI Eco Vision Studio — Smart Waste Classification System

**AI Eco Vision Studio** is an offline, computer vision-based waste classification web application built for the **Science & AI Exhibition 2027** at **Punjab Colleges, Bhara Kahu Campus**. It identifies **Plastic, Paper, Glass, Metal, and Organic** waste via live webcam or image upload and provides disposal guidance in **English and Urdu**.

**Developed By:** Mazz & Assadullah

---

## Key Features
- **Live Camera & Motion Tracking:** Uses OpenCV frame differencing (`cv2.absdiff`) to detect moving items above `2.5%` of the frame area and crop the target region before classification.
- **Image Upload Mode:** Supports instant classification of uploaded photos (`JPG`, `PNG`, `WEBP`, `AVIF`).
- **Offline Transfer Learning:** Extracts 1,280 visual features via frozen **MobileNetV2** and classifies items locally using **StandardScaler + Logistic Regression**[cite: 14].
- **Uncertainty Guardrail (`< 60%` Confidence):** Flags unclear or non-waste objects as `UNKNOWN` (*"Not sure - show another angle"*) instead of risking an incorrect bin assignment[cite: 14].
- **Bilingual Text & English Voice:** Displays color-coded recycling bins with English and Urdu text guidance (using locally hosted offline fonts in `static/fonts/`) plus browser `SpeechSynthesis` **English voice** playback[cite: 14].

---

## Dataset Collection & Preparation
- **Total Original Dataset:** **365 images** (**73 images per category** across `plastic`, `paper`, `glass`, `metal`, and `organic`).
- **Data Sources:** Built by **Mazz** and **Assadullah** combining original smartphone photographs captured on campus and at home (across varied indoor/outdoor lighting and backgrounds) with synthetic waste variations generated via **Google Flow** to improve angle and lighting diversity.
- **Leak-Free Augmentation:** Images are split **80/20 (stratified by class)** *before* applying 6× training augmentation (original, horizontal mirror, 8% zoomed center crop, brighter, darker, and higher contrast)[cite: 14].

---

## Model Evaluation & Accuracy
- **Original Dataset:** 365 images (73 per class)
- **Training Split (80%):** 292 original images → **1,752 augmented training samples**
- **Unseen Test Split (20%):** 73 original images (never seen during training)
- **Unseen Test Accuracy:** **89.04%** (`65 / 73` correct)

### Confusion Matrix (Unseen Test Set)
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