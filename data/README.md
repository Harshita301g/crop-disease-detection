# Dataset

Put the PlantVillage images here so the layout looks like:

    data/PlantVillage/
        Apple___Apple_scab/
            img1.jpg
            ...
        Apple___healthy/
        Tomato___Late_blight/
        ...

One folder per class, images inside. Nested folders such as
data/PlantVillage/PlantVillage/<classes> are detected automatically.

Download: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
Use the **color** folder (not grayscale or segmented).

No dataset yet? Run `python src/make_dummy_data.py` to generate a tiny
fake one and test that the pipeline works end to end.
