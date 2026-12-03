"""Train the crop disease classifier.

Usage:
    python src/train.py --data_dir data/PlantVillage
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

from utils import (MODELS_DIR, REPORTS_DIR, build_model, list_files,
                   make_dataset, save_class_names, split_data)


def plot_history(histories):
    acc = sum((h.history["accuracy"] for h in histories), [])
    val = sum((h.history["val_accuracy"] for h in histories), [])
    loss = sum((h.history["loss"] for h in histories), [])
    vloss = sum((h.history["val_loss"] for h in histories), [])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(acc, label="train"); ax[0].plot(val, label="val")
    ax[0].set_title("Accuracy"); ax[0].legend()
    ax[1].plot(loss, label="train"); ax[1].plot(vloss, label="val")
    ax[1].set_title("Loss"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/PlantVillage")
    ap.add_argument("--epochs", type=int, default=8, help="frozen-base epochs")
    ap.add_argument("--fine_tune_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_pretrained", action="store_true",
                    help="skip ImageNet weights (only for offline smoke tests)")
    args = ap.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    paths, labels, class_names = list_files(args.data_dir)
    print(f"Found {len(paths)} images in {len(class_names)} classes")
    save_class_names(class_names)
    (xtr, ytr), (xva, yva), (xte, yte) = split_data(paths, labels)
    print(f"train={len(xtr)} val={len(xva)} test={len(xte)}")

    train_ds = make_dataset(xtr, ytr, args.batch_size, training=True)
    val_ds = make_dataset(xva, yva, args.batch_size)

    model, base = build_model(len(class_names), pretrained=not args.no_pretrained)
    ckpt = str(MODELS_DIR / "crop_model.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    # Phase 1: train only the new classifier head
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    histories = [h1]

    # Phase 2: unfreeze the top of MobileNetV2 and fine-tune at a low LR
    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs,
                       callbacks=callbacks)
        histories.append(h2)

    plot_history(histories)
    model.save(ckpt)
    print(f"Saved model to {ckpt}")
    print("Next: python src/evaluate.py --data_dir", args.data_dir)


if __name__ == "__main__":
    main()
