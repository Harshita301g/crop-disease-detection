"""Evaluate on the held-out test split: report + confusion matrix."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from utils import (MODELS_DIR, REPORTS_DIR, list_files, load_class_names,
                   make_dataset, split_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/PlantVillage")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    REPORTS_DIR.mkdir(exist_ok=True)
    paths, labels, _ = list_files(args.data_dir)
    _, _, (xte, yte) = split_data(paths, labels)
    class_names = load_class_names()

    model = keras.models.load_model(MODELS_DIR / "crop_model.keras")
    probs = model.predict(make_dataset(xte, yte, args.batch_size))
    y_pred = probs.argmax(axis=1)

    report = classification_report(yte, y_pred, labels=range(len(class_names)),
                                   target_names=class_names, zero_division=0)
    print(report)
    (REPORTS_DIR / "classification_report.txt").write_text(report)

    cm = confusion_matrix(yte, y_pred, labels=range(len(class_names)))
    size = max(6, len(class_names) * 0.35)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=130)
    print(f"Test accuracy: {np.mean(y_pred == yte):.4f}")
    print(f"Saved reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
