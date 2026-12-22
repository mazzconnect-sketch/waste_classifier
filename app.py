import base64
import copy
import gc
import io
import os
import pickle
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms

app = Flask(__name__)

MODEL_PATH = "eco_vision_model.pkl"
RETRAIN_PIN = "2027"
CONFIDENCE_THRESHOLD = 60.0
DEFAULT_CLASSES = ["plastic", "paper", "glass", "metal", "organic"]

BIN_GUIDANCE = {
    "plastic": {
        "bin_name": "Blue Recycling Bin (Plastic)",
        "bin_color": "#0284c7",
        "en_guidance": "Empty any leftover liquid, flatten the plastic item, and place it in the Blue Plastic Bin.",
        "ur_guidance": "پلاسٹک کی بوتل یا پیکٹ خالی کر کے دبائیں اور نیلے ری سائیکلنگ ڈبے میں ڈالیں۔",
    },
    "paper": {
        "bin_name": "Green Recycling Bin (Paper)",
        "bin_color": "#16a34a",
        "en_guidance": "Keep paper and cardboard dry and clean, flatten boxes, and place in the Green Paper Bin.",
        "ur_guidance": "کاغذ اور گتے کو خشک اور صاف رکھیں، ڈبوں کو تہہ کریں اور سبز ڈبے میں ڈالیں۔",
    },
    "glass": {
        "bin_name": "Yellow Recycling Bin (Glass)",
        "bin_color": "#ca8a04",
        "en_guidance": "Rinse the glass bottle or jar, remove metal lids, and place carefully in the Yellow Glass Bin.",
        "ur_guidance": "شیشے کی بوتل یا جار کو دھو لیں، ڈھکن اتاریں اور احتیاط سے پیلے ڈبے میں ڈالیں۔",
    },
    "metal": {
        "bin_name": "Grey Recycling Bin (Metal)",
        "bin_color": "#475569",
        "en_guidance": "Empty and rinse cans or tins, crush if safe, and place in the Grey Metal Bin.",
        "ur_guidance": "دھاتی ڈبے یا کین خالی کر کے دھو لیں اور سرمئی (گرے) ڈبے میں ڈالیں۔",
    },
    "organic": {
        "bin_name": "Brown Compost Bin (Organic)",
        "bin_color": "#9a3412",
        "en_guidance": "Separate from plastic bags and place food scraps, peels, or leaves in the Brown Compost Bin.",
        "ur_guidance": "پلاسٹک تھیلی سے الگ کر کے پھلوں کے چھلکے اور بچا ہوا کھانا بھورے کمپوسٹ ڈبے میں ڈالیں۔",
    },
    "unknown": {
        "bin_name": "Not Recognized / Non-Waste Item",
        "bin_color": "#6b7280",
        "en_guidance": "Not sure - item does not belong to the 5 waste categories, or needs a clearer angle in good lighting.",
        "ur_guidance": "یقین نہیں ہے — یہ چیز ان پانچ کچرے کی اقسام میں شامل نہیں یا بہتر روشنی میں واضح زاویے کی ضرورت ہے۔",
    },
}

NON_WASTE_KEYWORDS = (
    "sweatshirt", "jersey", "cardigan", "suit", "coat", "shirt", "jean", "pajama",
    "poncho", "abaya", "kimono", "vest", "apron", "miniskirt", "hoopskirt", "sarong",
    "brassiere", "diaper", "sock", "mitten", "glove", "tie", "stole", "wool", "velvet",
    "hat", "cap", "helmet", "bonnet", "sombrero", "bearskin", "mortarboard", "wig",
    "mask", "sunglass", "eyeglasses", "spectacles", "neck brace", "bikini", "maillot",
    "sandal", "clog", "boot", "shoe", "groom", "scuba", "player", "person", "face",
    "hand", "finger", "laptop", "notebook", "monitor", "screen", "television", "phone",
    "cellular", "ipod", "mouse", "keyboard", "remote", "camera", "watch", "clock",
    "chair", "couch", "sofa", "bed", "desk", "table", "bookcase", "wardrobe", "curtain",
    "window", "door", "barbershop", "library", "office", "studio", "home theater",
)

device = torch.device("cpu")
weights = models.MobileNet_V2_Weights.DEFAULT
imagenet_categories = weights.meta.get("categories", [])
mobilenet = models.mobilenet_v2(weights=weights)
imagenet_head = copy.deepcopy(mobilenet.classifier).eval().to(device)
mobilenet.classifier = nn.Identity()
mobilenet.eval()
mobilenet.to(device)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

face_cascade = None
CascadeClass = getattr(cv2, "CascadeClassifier", None)
if CascadeClass is not None and hasattr(cv2, "data"):
    cascade_file = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.exists(cascade_file):
        loaded = CascadeClass(cascade_file)
        if not loaded.empty():
            face_cascade = loaded


def load_classifier():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run python train_model.py first.")
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    if isinstance(bundle, dict):
        clf = bundle.get("model") or bundle.get("classifier") or bundle.get("clf")
        scaler = bundle.get("scaler")
        classes = bundle.get("classes") or bundle.get("class_names") or DEFAULT_CLASSES
        return scaler, clf, list(classes)
    if isinstance(bundle, (tuple, list)):
        if len(bundle) == 3:
            return bundle[0], bundle[1], list(bundle[2])
        if len(bundle) == 2:
            return None, bundle[0], list(bundle[1])
    return None, bundle, DEFAULT_CLASSES


scaler, classifier, class_names = load_classifier()

prev_gray = None
last_box = None
last_box_time = 0.0


def decode_data_url(data_url: str, max_dim: int = 800) -> np.ndarray:
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        pil_img.thumbnail((max_dim, max_dim))
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return bgr

    h, w = bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr


def encode_data_url(bgr: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    b64 = base64.b64encode(buf).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def contains_human_face(bgr: np.ndarray) -> bool:
    if face_cascade is None:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40)
    )
    return len(faces) > 0


def is_non_waste_semantic(feat_tensor: torch.Tensor) -> bool:
    if not imagenet_categories:
        return False
    with torch.no_grad():
        logits = imagenet_head(feat_tensor)
        top3 = torch.topk(logits, k=3, dim=1).indices[0].tolist()
    for idx in top3:
        if 0 <= idx < len(imagenet_categories):
            cat_name = imagenet_categories[idx].lower()
            if any(kw in cat_name for kw in NON_WASTE_KEYWORDS):
                return True
    return False


def classify_bgr(target_bgr: np.ndarray, full_bgr: np.ndarray = None):
    if contains_human_face(target_bgr) or (full_bgr is not None and contains_human_face(full_bgr)):
        return "UNKNOWN", 32.0

    small_bgr = cv2.resize(target_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat_tensor = mobilenet(tensor)
        if is_non_waste_semantic(feat_tensor):
            return "UNKNOWN", 35.0
        features = feat_tensor.cpu().numpy()

    if scaler is not None:
        features = scaler.transform(features)

    probs = classifier.predict_proba(features)[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx] * 100.0)
    raw_label = str(class_names[best_idx]).lower()

    if confidence < CONFIDENCE_THRESHOLD:
        return "UNKNOWN", round(confidence, 1)

    return raw_label.upper(), round(confidence, 1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/track", methods=["POST"])
def track():
    global prev_gray, last_box, last_box_time
    data = request.get_json(silent=True) or {}
    frame_url = data.get("frame")
    if not frame_url:
        return jsonify({"box": None})

    frame = decode_data_url(frame_url, max_dim=480)
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_gray is None or prev_gray.shape != gray.shape:
        prev_gray = gray
        return jsonify({"box": None})

    diff = cv2.absdiff(prev_gray, gray)
    prev_gray = gray

    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.025 * (w * h)
    best_rect = None
    best_area = 0.0

    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area and area > best_area:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 0.92 * w or bh < 0.92 * h:
                best_area = area
                best_rect = [
                    round(x / w, 4),
                    round(y / h, 4),
                    round(bw / w, 4),
                    round(bh / h, 4),
                ]

    now = time.time()
    if best_rect is not None:
        last_box = best_rect
        last_box_time = now
        return jsonify({"box": best_rect})

    if last_box is not None and (now - last_box_time) <= 1.5:
        return jsonify({"box": last_box})

    last_box = None
    return jsonify({"box": None})


@app.route("/predict", methods=["POST"])
def predict():
    global prev_gray, last_box
    data = request.get_json(silent=True) or {}
    image_url = data.get("image")
    box = data.get("box")
    source = data.get("source", "upload")

    if not image_url:
        return jsonify({"error": "No image provided"}), 400

    full_bgr = decode_data_url(image_url, max_dim=800)
    h, w = full_bgr.shape[:2]
    annotated = full_bgr.copy()
    target_crop = full_bgr

    if source == "camera" and isinstance(box, list) and len(box) == 4:
        nx, ny, nw, nh = box
        pad_x = int(nw * w * 0.08)
        pad_y = int(nh * h * 0.08)
        x1 = max(0, int(nx * w) - pad_x)
        y1 = max(0, int(ny * h) - pad_y)
        x2 = min(w, int((nx + nw) * w) + pad_x)
        y2 = min(h, int((ny + nh) * h) + pad_y)

        if (x2 - x1) > 20 and (y2 - y1) > 20:
            target_crop = full_bgr[y1:y2, x1:x2]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 3)

    label, confidence = classify_bgr(target_crop, full_bgr)
    guide = BIN_GUIDANCE.get(label.lower(), BIN_GUIDANCE["unknown"])
    preview_b64 = encode_data_url(annotated)

    if source == "camera":
        prev_gray = None
        last_box = None

    gc.collect()

    return jsonify({
        "class_name": label,
        "confidence": confidence,
        "bin_name": guide["bin_name"],
        "bin_color": guide["bin_color"],
        "en_guidance": guide["en_guidance"],
        "ur_guidance": guide["ur_guidance"],
        "preview_image": preview_b64,
    })


@app.route("/retrain", methods=["POST"])
def retrain():
    global scaler, classifier, class_names
    data = request.get_json(silent=True) or {}
    if str(data.get("pin", "")) != RETRAIN_PIN:
        return jsonify({"error": "Invalid PIN"}), 403
    import subprocess
    subprocess.run(["python", "train_model.py"], check=True)
    scaler, classifier, class_names = load_classifier()
    return jsonify({"status": "Retrained successfully"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)