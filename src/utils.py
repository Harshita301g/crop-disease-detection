"""Shared helpers: data loading, splitting, model building."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
IMG_SIZE = (224, 224)
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTOTUNE = tf.data.AUTOTUNE


def find_dataset_root(data_dir):
    """Descend through single-child wrapper folders to reach the class folders."""
    p = Path(data_dir)
    if not p.exists():
        raise SystemExit(f"Data folder not found: {p}. See data/README.md")
    while True:
        subdirs = [d for d in p.iterdir() if d.is_dir()]
        if len(subdirs) == 1 and any(d.is_dir() for d in subdirs[0].iterdir()):
            p = subdirs[0]
        else:
            return p


def list_files(data_dir):
    root = find_dataset_root(data_dir)
    class_names = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for idx, name in enumerate(class_names):
        for f in (root / name).iterdir():
            if f.suffix.lower() in EXTS:
                paths.append(str(f))
                labels.append(idx)
    if not paths:
        raise SystemExit(f"No images found under {root}. See data/README.md")
    return np.array(paths), np.array(labels), class_names


def split_data(paths, labels):
    """Stratified 70 / 15 / 15 train / val / test split (deterministic)."""
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    p_va, p_te, y_va, y_te = train_test_split(
        p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return (p_tr, y_tr), (p_va, y_va), (p_te, y_te)


def _load(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img.set_shape((*IMG_SIZE, 3))
    return img, label


def make_dataset(paths, labels, batch_size=32, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def build_model(num_classes, pretrained=True):
    """MobileNetV2 transfer-learning model. Augmentation + rescaling live inside."""
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.1),
    ], name="augmentation")
    base = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False,
        weights="imagenet" if pretrained else None)
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = augment(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def save_class_names(class_names):
    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))


def load_class_names():
    return json.loads((MODELS_DIR / "class_names.json").read_text())
