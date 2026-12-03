"""Gradio web app. Run:  python app.py   then open http://127.0.0.1:7860"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
from predict import get_remedy, predict_image, pretty


def infer(img):
    if img is None:
        return {}, "Upload a leaf image first."
    results = predict_image(img, top_k=3)
    top_name, top_p = results[0]
    crop, disease = pretty(top_name)
    msg = (f"### {crop}: {disease}\n"
           f"**Confidence:** {top_p:.1%}\n\n"
           f"**Suggested action:** {get_remedy(top_name)}")
    if top_p < 0.6:
        msg += "\n\n_Low confidence. Try a clearer, close-up photo of a single leaf._"
    label = {f"{pretty(n)[0]} - {pretty(n)[1]}": p for n, p in results}
    return label, msg


demo = gr.Interface(
    fn=infer,
    inputs=gr.Image(type="pil", label="Leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="Top predictions"),
             gr.Markdown(label="Advice")],
    title="Crop Disease Detection",
    description="Upload a photo of a plant leaf to identify the disease and get a suggested remedy.",
)

if __name__ == "__main__":
    demo.launch()
