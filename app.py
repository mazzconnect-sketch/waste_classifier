import os
import io
import base64
import pickle
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, jsonify
from train_model import (
    MODEL_PATH,
    get_feature_extractor,
    extract_features,
    train_and_evaluate,
)

app = Flask(__name__)

CONFIDENCE_THRESHOLD = 60.0
RETRAIN_PIN = "2027"

BIN_GUIDANCE = {
    "plastic": {
        "bin": "Blue Recycling Bin (Plastic)",
        "color": "#0284c7",
        "en": "Empty any leftover liquid, flatten the plastic item, and place it in the Blue Plastic Bin.",
        "ur": "پلاسٹک کی بوتل یا پیکٹ خالی کر کے دبائیں اور نیلے ری سائیکلنگ ڈبے میں ڈالیں۔",
    },
    "paper": {
        "bin": "Green Recycling Bin (Paper)",
        "color": "#16a34a",
        "en": "Keep paper and cardboard clean and dry, flatten boxes, and place in the Green Paper Bin.",
        "ur": "کاغذ اور گتے کو خشک اور صاف رکھیں، تہہ کریں اور سبز ڈبے میں ڈالیں۔",
    },
    "glass": {
        "bin": "Yellow Recycling Bin (Glass)",
        "color": "#ca8a04",
        "en": "Rinse glass jars or bottles carefully without breaking them and place in the Yellow Glass Bin.",
        "ur": "شیشے کی بوتل یا جار کو احتیاط سے دھو کر پیلے ری سائیکلنگ ڈبے میں رکھیں۔",
    },
    "metal": {
        "bin": "Grey Recycling Bin (Metal)",
        "color": "#475569",
        "en": "Rinse aluminum cans or metal tins clean and place them in the Grey Metal Bin.",
        "ur": "دھاتی ڈبے یا کین کو صاف کر کے سرمئی میٹل بن میں ڈالیں۔",
    },
    "organic": {
        "bin": "Brown Compost Bin (Organic)",
        "color": "#c2410c",
        "en": "Place food scraps, fruit peels, and garden waste into the Brown Compost Bin.",
        "ur": "پھلوں کے چھلکے اور بچا ہوا کھانا بھورے کمپوسٹ ڈبے میں ڈالیں۔",
    },
    "unknown": {
        "bin": "Uncertain - Show Another Angle",
        "color": "#64748b",
        "en": "Not sure - show another angle or hold a single waste item clearly against a plain background.",
        "ur": "واضح شناخت نہیں ہو سکی — براہ کرم شے کو کسی دوسرے زاویے سے کیمرے کے سامنے رکھیں۔",
    },
}

# Load MobileNetV2 feature extractor and trained classifier once at startup
if not os.path.exists(MODEL_PATH):
    train_and_evaluate(save_report=True)

extractor = get_feature_extractor()
with open(MODEL_PATH, "rb") as f:
    model_bundle = pickle.load(f)

classifier = model_bundle.get("pipeline") or model_bundle.get("model")
class_names = model_bundle["classes"]
prev_gray_frame = None


def decode_base64_image(data_url):
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw_bytes)).convert("RGB")


def encode_annotated_image(bgr_img):
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/track", methods=["POST"])
def track_motion():
    global prev_gray_frame
    payload = request.get_json(silent=True) or {}
    img_data = payload.get("image")
    if not img_data:
        return jsonify({"found": False, "box": None})

    pil_img = decode_base64_image(img_data)
    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (15, 15), 0)

    if prev_gray_frame is None or prev_gray_frame.shape != gray.shape:
        prev_gray_frame = gray
        return jsonify({"found": False, "box": None})

    # Frame differencing isolates moving objects in front of the camera
    diff = cv2.absdiff(prev_gray_frame, gray)
    prev_gray_frame = gray

    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return jsonify({"found": False, "box": None})

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < (w * h * 0.025):
        return jsonify({"found": False, "box": None})

    x, y, bw, bh = cv2.boundingRect(largest)
    return jsonify({
        "found": True,
        "box": {
            "x": round(x / w, 4),
            "y": round(y / h, 4),
            "w": round(bw / w, 4),
            "h": round(bh / h, 4),
        },
    })


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    img_data = payload.get("image")
    box = payload.get("box")

    if not img_data:
        return jsonify({"error": "No image provided"}), 400

    pil_img = decode_base64_image(img_data)
    w, h = pil_img.size

    # Crop to the tracked bounding box when available from live camera
    crop_img = pil_img
    rect = None
    if isinstance(box, dict) and all(k in box for k in ("x", "y", "w", "h")):
        x1 = max(0, int(box["x"] * w))
        y1 = max(0, int(box["y"] * h))
        x2 = min(w, int((box["x"] + box["w"]) * w))
        y2 = min(h, int((box["y"] + box["h"]) * h))
        if (x2 - x1) > 25 and (y2 - y1) > 25:
            crop_img = pil_img.crop((x1, y1, x2, y2))
            rect = (x1, y1, x2, y2)

    features = extract_features(crop_img, extractor).reshape(1, -1)
    probs = classifier.predict_proba(features)[0]
    best_idx = int(np.argmax(probs))
    confidence = round(float(probs[best_idx]) * 100, 1)

    if confidence < CONFIDENCE_THRESHOLD:
        display_label = "UNKNOWN"
        advice = BIN_GUIDANCE["unknown"]
        box_color = (100, 116, 139)
    else:
        raw_label = class_names[best_idx].lower()
        display_label = raw_label.upper()
        advice = BIN_GUIDANCE[raw_label]
        box_color = (34, 197, 94)

    # Draw clean bounding box and prediction tag on returned preview
    annotated = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if rect is None:
        pad_x, pad_y = int(w * 0.08), int(h * 0.08)
        rect = (pad_x, pad_y, w - pad_x, h - pad_y)

    cv2.rectangle(annotated, (rect[0], rect[1]), (rect[2], rect[3]), box_color, 3)
    tag_text = f"{display_label} ({confidence}%)"
    cv2.putText(
        annotated,
        tag_text,
        (rect[0], max(28, rect[1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        box_color,
        2,
    )

    return jsonify({
        "label": display_label,
        "confidence": confidence,
        "advice": advice,
        "annotated_image": encode_annotated_image(annotated),
    })


@app.route("/retrain", methods=["POST"])
def retrain():
    global classifier, class_names
    payload = request.get_json(silent=True) or {}
    if payload.get("pin") != RETRAIN_PIN:
        return jsonify({"message": "Retrain endpoint locked for exhibition safety."}), 403

    acc, n_train, n_test = train_and_evaluate(save_report=True)
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    classifier = bundle.get("pipeline") or bundle.get("model")
    class_names = bundle["classes"]

    return jsonify({
        "message": f"Retrained on {n_train} samples ({n_test} test images) - Accuracy: {acc}%",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)