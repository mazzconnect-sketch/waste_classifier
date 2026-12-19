import os
import pickle
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_DIR = "Photos"
MODEL_PATH = "eco_vision_model.pkl"
REPORT_PATH = "evaluation_report.txt"
CLASSES = ["plastic", "paper", "glass", "metal", "organic"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif")

# Standard ImageNet normalization expected by MobileNetV2
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_feature_extractor():
    # Load pretrained MobileNetV2 and remove its 1000-class head to get 1,280 features
    weights = models.MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    return backbone


def extract_features(pil_img, extractor):
    rgb_img = pil_img.convert("RGB")
    tensor = IMG_TRANSFORM(rgb_img).unsqueeze(0)
    with torch.no_grad():
        vec = extractor(tensor).squeeze(0).numpy()
    return vec


def make_training_variants(pil_img):
    # Create 6 variations from a single training image to reduce overfitting
    base = pil_img.convert("RGB").resize((224, 224))
    w, h = base.size
    crop_box = (int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92))
    zoomed = base.crop(crop_box).resize((224, 224))

    return [
        base,
        ImageOps.mirror(base),
        zoomed,
        ImageEnhance.Brightness(base).enhance(1.18),
        ImageEnhance.Brightness(base).enhance(0.84),
        ImageEnhance.Contrast(base).enhance(1.20),
    ]


def collect_original_images():
    images = []
    labels = []
    for idx, category in enumerate(CLASSES):
        folder = os.path.join(DATA_DIR, category)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing dataset folder: {folder}")

        files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(VALID_EXTS)]
        for fname in files:
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                images.append(img)
                labels.append(idx)
            except Exception as exc:
                print(f"Skipping unreadable file {fpath}: {exc}")

    return images, np.array(labels)


def train_and_evaluate(save_report=True):
    print("Loading original dataset images...")
    images, labels = collect_original_images()
    total_count = len(images)
    if total_count < 25:
        raise ValueError(f"Need at least 25 images across 5 folders; found {total_count}.")

    # Split 80/20 BEFORE augmentation so no augmented copy leaks into the test set
    indices = np.arange(total_count)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=labels,
        random_state=42,
    )

    extractor = get_feature_extractor()

    # Build augmented training features from the 80% split only
    X_train, y_train = [], []
    for i in train_idx:
        for variant in make_training_variants(images[i]):
            X_train.append(extract_features(variant, extractor))
            y_train.append(labels[i])

    # Build clean, un-augmented test features from the 20% holdout split
    X_test, y_test = [], []
    for i in test_idx:
        X_test.append(extract_features(images[i], extractor))
        y_test.append(labels[i])

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)

    # Train standardized Logistic Regression classifier
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )
    clf.fit(X_train, y_train)

    # Evaluate on unseen 20% test images
    preds = clf.predict(X_test)
    test_acc = round(accuracy_score(y_test, preds) * 100, 2)
    cm = confusion_matrix(y_test, preds)
    cls_rep = classification_report(y_test, preds, target_names=CLASSES, zero_division=0)

    summary = (
        f"Total Original Images : {total_count}\n"
        f"Train Split (80%)     : {len(train_idx)} originals -> {len(X_train)} augmented samples\n"
        f"Unseen Test Split (20%): {len(test_idx)} originals\n"
        f"Unseen Test Accuracy  : {test_acc}%\n\n"
        f"Per-Class Metrics:\n{cls_rep}\n"
        f"Confusion Matrix (rows=actual, cols=predicted {CLASSES}):\n{cm}\n"
    )
    print("\n" + summary)

    if save_report:
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write(summary)
        print(f"Saved evaluation report to {REPORT_PATH}")

    # Save model bundle (keeps both 'pipeline' and 'model' keys for full compatibility)
    bundle = {
        "pipeline": clf,
        "model": clf,
        "classes": CLASSES,
        "test_accuracy": test_acc,
        "confusion_matrix": cm.tolist(),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved trained model to {MODEL_PATH}")
    return test_acc, len(X_train), len(X_test)


if __name__ == "__main__":
    train_and_evaluate(save_report=True)