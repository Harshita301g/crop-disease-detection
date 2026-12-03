"""Predict the disease from a single leaf image.

Usage:
    python src/predict.py path/to/leaf.jpg
"""
import json
import sys
from functools import lru_cache

import numpy as np
from PIL import Image
from tensorflow import keras

from utils import IMG_SIZE, MODELS_DIR, ROOT, load_class_names


@lru_cache(maxsize=1)
def _load():
    model = keras.models.load_model(MODELS_DIR / "crop_model.keras")
    return model, load_class_names()


def pretty(name):
    crop, _, disease = name.partition("___")
    return crop.replace("_", " "), disease.replace("_", " ")


def get_remedy(name):
    remedies = json.loads((ROOT / "remedies.json").read_text())
    if name in remedies:
        return remedies[name]
    if "healthy" in name.lower():
        return "The plant looks healthy. Keep up regular watering, nutrition and monitoring."
    return remedies["_default"]


def predict_image(img, top_k=3):
    """img: PIL.Image. Returns list of (class_name, probability)."""
    model, class_names = _load()
    arr = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")[None]
    probs = model.predict(arr, verbose=0)[0]
    top = probs.argsort()[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in top]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python src/predict.py <image_path>")
    results = predict_image(Image.open(sys.argv[1]))
    for name, p in results:
        crop, disease = pretty(name)
        print(f"{crop} - {disease}: {p:.1%}")
    print("\nSuggested action:", get_remedy(results[0][0]))
