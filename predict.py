import sys
import pickle
from PIL import Image
from train_model import MODEL_PATH, get_feature_extractor, extract_features

CONFIDENCE_THRESHOLD = 60.0


def load_trained_model(model_path=MODEL_PATH):
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    pipeline = bundle.get("pipeline") or bundle.get("model")
    classes = bundle["classes"]
    return pipeline, classes


def predict_image_file(image_path):
    pipeline, classes = load_trained_model()
    extractor = get_feature_extractor()

    img = Image.open(image_path).convert("RGB")
    features = extract_features(img, extractor).reshape(1, -1)

    probs = pipeline.predict_proba(features)[0]
    best_idx = int(probs.argmax())
    confidence = round(float(probs[best_idx]) * 100, 2)

    if confidence < CONFIDENCE_THRESHOLD:
        return "UNKNOWN", confidence, "Not sure - show another angle"

    label = classes[best_idx]
    return label, confidence, f"Sort into {label.upper()} bin"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    pred_label, conf, note = predict_image_file(sys.argv[1])
    print(f"Prediction : {pred_label}")
    print(f"Confidence : {conf}%")
    print(f"Guidance   : {note}")