# AI Eco Vision Studio — Smart Waste Classification System

**AI Eco Vision Studio** is an offline, computer vision-based waste classification web application built for the **PGC Rawalpindi/Islamabad Science & AI Exhibition 2027**. It identifies **Plastic, Paper, Glass, Metal, and Organic** waste via live webcam or image upload and provides disposal guidance in **English and Urdu**.

**Developed By:** Mazz & Assadullah

---

## Key Features
- **Live Camera & Motion Tracking:** Uses OpenCV frame differencing (`cv2.absdiff`) to detect moving objects and lock onto a target bounding box in real time.
- **Image Upload Mode:** Supports instant classification of uploaded photos (`JPG`, `PNG`, `WEBP`, `AVIF`).
- **Offline Transfer Learning:** Extracts 1,280 visual features via frozen **MobileNetV2** and classifies items locally using **StandardScaler + Logistic Regression**.
- **Uncertainty Rejection (`< 45%` Confidence):** Flags unclear or non-waste items as `UNKNOWN` (*"Not sure - show another angle"*) instead of forcing an incorrect bin.
- **Bilingual Guidance & Voice:** Displays color-coded recycling bins with English and Urdu instructions plus local browser `SpeechSynthesis` audio.

---

## Model Evaluation & Accuracy
To prevent data leakage, original dataset images are split **80/20 (stratified)** *before* applying 6x training augmentation (mirroring, center crop, brightness, and contrast variations).

- **Original Dataset:** 65 images across 5 categories (`plastic`, `paper`, `glass`, `metal`, `organic`)
- **Training Split (80%):** 52 original images → 312 augmented training samples
- **Unseen Test Split (20%):** 13 original images (never seen during training)
- **Unseen Test Accuracy:** **100.0%**

### Confusion Matrix (Unseen Test Set)
| Actual \ Predicted | Plastic | Paper | Glass | Metal | Organic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plastic** | **3** | 0 | 0 | 0 | 0 |
| **Paper** | 0 | **2** | 0 | 0 | 0 |
| **Glass** | 0 | 0 | **3** | 0 | 0 |
| **Metal** | 0 | 0 | 0 | **3** | 0 |
| **Organic** | 0 | 0 | 0 | 0 | **2** |

---

## Installation & Offline Setup

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt