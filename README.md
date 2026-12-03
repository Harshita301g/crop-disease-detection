# Crop Disease Detection (Computer Vision)

Upload a photo of a plant leaf and the app identifies the disease and suggests a remedy.
Built with TensorFlow/Keras (MobileNetV2 transfer learning) and Gradio.

## Project structure

    crop-disease-detection/
    ├── app.py                 # Gradio web app
    ├── remedies.json          # disease -> suggested action
    ├── requirements.txt
    ├── data/                  # put the dataset here (see data/README.md)
    ├── models/                # trained model is saved here
    ├── reports/               # curves, confusion matrix, metrics
    └── src/
        ├── utils.py           # data loading, split, model
        ├── train.py           # 2-phase training (head, then fine-tune)
        ├── evaluate.py        # test-set metrics
        ├── predict.py         # single-image prediction (CLI)
        └── make_dummy_data.py # tiny fake dataset for a quick test

## Setup in VS Code

1. Install Python 3.10 - 3.12 and VS Code (with the Python extension).
2. Unzip the project, then **File > Open Folder** and choose `crop-disease-detection`.
3. Open the terminal (Ctrl+`) and create the environment:

       python -m venv .venv
       # Windows:  .venv\Scripts\activate
       # Mac/Linux: source .venv/bin/activate
       pip install -r requirements.txt

4. Press Ctrl+Shift+P, choose **Python: Select Interpreter**, and pick `.venv`.

## Get the data

Download PlantVillage from Kaggle (color images) and place the class folders in
`data/PlantVillage/`. Details are in `data/README.md`.

Quick pipeline test without the real data:

    python src/make_dummy_data.py
    python src/train.py --epochs 2 --fine_tune_epochs 0

## Run

    python src/train.py --data_dir data/PlantVillage     # train (GPU recommended)
    python src/evaluate.py --data_dir data/PlantVillage  # metrics + confusion matrix
    python src/predict.py some_leaf.jpg                  # CLI prediction
    python app.py                                        # web app at http://127.0.0.1:7860

You can also use the Run and Debug panel (F5): Train, Evaluate and Run Web App
configurations are included.

## Expected results

With the full PlantVillage color dataset (about 54k images, 38 classes), expect roughly
95 - 99% test accuracy. On CPU, training takes a long time. Try `--epochs 3
--fine_tune_epochs 2` first, or use a free Google Colab GPU.

## Notes and limitations

- PlantVillage photos are taken on plain backgrounds, so accuracy on real field photos
  will be lower. For a stronger project, add your own field photos as extra images
  in the class folders and retrain.
- Remedies are general guidance only. Confirm with a local agriculture officer.
- Ideas to extend: Grad-CAM heatmaps, TFLite export for mobile, Telugu-language advice,
  deploy on Hugging Face Spaces.
