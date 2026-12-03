"""Generate a tiny fake dataset (colored noise) to smoke-test the pipeline."""
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(__file__).resolve().parent.parent / "data" / "PlantVillage"
classes = {"Tomato___healthy": (40, 160, 60),
           "Tomato___Late_blight": (110, 80, 40),
           "Potato___Early_blight": (170, 150, 50)}
rng = np.random.default_rng(0)
for name, color in classes.items():
    (out / name).mkdir(parents=True, exist_ok=True)
    for i in range(40):
        noise = rng.integers(-35, 35, (128, 128, 3))
        img = np.clip(np.array(color) + noise, 0, 255).astype("uint8")
        Image.fromarray(img).save(out / name / f"{i}.jpg")
print("Dummy data written to", out)
