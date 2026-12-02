# 🦟 Malard

Malard is an AI model that looks at a microscope image of a red blood cell and says whether it is infected with the malaria parasite, plus a web app to demo it.

- **Data:** [Cell Images for Detecting Malaria](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) on Kaggle — 27,558 single-cell images from the NIH, half parasitized and half uninfected.
- **Model:** MobileNetV2 pre-trained on ImageNet, fine-tuned in Google Colab, exported to TensorFlow Lite (about 9 MB).
- **App:** Streamlit. Upload a cell image or pick a bundled sample and get a prediction with a confidence score.

> Malard is a learning project, not a medical device. Do not use it to diagnose anyone.

## Repo layout

```
notebooks/malard_training.ipynb   Colab notebook: download data, train, test, export
app.py                            the web app
requirements.txt                  what the app needs to run
model/                            the trained model goes here
```

## Step 1 — Train the model in Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com), choose **File → Open notebook → GitHub**, paste this repo's URL and open `notebooks/malard_training.ipynb`. (Or download the notebook and use **File → Upload notebook**.)
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. It takes roughly 10–15 minutes.
4. The last cell downloads `malard_model.zip` to your computer.

The dataset downloads automatically through `kagglehub`. If Kaggle asks for a login, create an API token at kaggle.com → Settings → API and run `kagglehub.login()` in the notebook.

## Step 2 — Add the model to the repo

Unzip `malard_model.zip` into the `model/` folder so you have `model/malard.tflite`, then commit and push:

```bash
git add model
```

```bash
git commit -m "Add trained Malard model"
```

```bash
git push
```

## Step 3 — Run the app on your computer

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

It opens at http://localhost:8501. If `ai-edge-litert` won't install on your machine, `pip install tensorflow` instead — the app falls back to it automatically.

## Step 4 — Put it online to show people

[Streamlit Community Cloud](https://share.streamlit.io) hosts it for free:

1. Sign in with GitHub and click **Create app**.
2. Pick this repository and branch, and set the main file to `app.py`.
3. Click **Deploy**. You get a public link you can share.

## How it works

1. Each image is resized to 128×128 pixels.
2. MobileNetV2 turns it into a set of visual features; a small final layer converts those into one number, the probability that the cell is parasitized.
3. The data is split 80% training, 10% validation, 10% test. The test images are never seen during training, and the scores from them (accuracy, sensitivity, specificity) are shown in the app's sidebar.

The model only understands single-cell crops like the ones in the dataset. A photo of a whole blood smear, or anything else, will give a meaningless answer.
