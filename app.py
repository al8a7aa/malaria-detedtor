"""Malard - malaria cell classifier web app.

Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

MODEL_DIR = Path(__file__).parent / "model"
MODEL_PATH = MODEL_DIR / "malard.tflite"
SAMPLES_DIR = MODEL_DIR / "samples"

st.set_page_config(page_title="Malard", page_icon="🦟", layout="centered")


@st.cache_resource
def load_model():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # fall back to full TensorFlow if LiteRT isn't installed
        from tensorflow.lite import Interpreter
    interpreter = Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    return interpreter


def read_json(name, default):
    path = MODEL_DIR / name
    return json.loads(path.read_text()) if path.exists() else default


def predict(image: Image.Image) -> float:
    """Return the probability (0-1) that the cell is parasitized."""
    interpreter = load_model()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    _, height, width, _ = inp["shape"]
    # The model does its own pixel scaling, so it takes plain 0-255 values.
    resized = image.convert("RGB").resize((int(width), int(height)), Image.BILINEAR)
    interpreter.set_tensor(inp["index"], np.asarray(resized, dtype=np.float32)[None])
    interpreter.invoke()
    return float(interpreter.get_tensor(out["index"])[0][0])


st.title("🦟 Malard")
st.write(
    "Upload a microscope image of a single stained red blood cell and Malard "
    "will estimate whether it is infected with the malaria parasite."
)

if not MODEL_PATH.exists():
    st.error(
        "No trained model found. Run `notebooks/malard_training.ipynb` in Google "
        "Colab, then unzip the downloaded `malard_model.zip` into the `model/` "
        "folder so that `model/malard.tflite` exists."
    )
    st.stop()

labels = read_json("labels.json", {"class_names": ["Uninfected", "Parasitized"]})
negative_name, positive_name = labels["class_names"]
metrics = read_json("metrics.json", None)
samples = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []

with st.sidebar:
    st.header("About the model")
    st.write(
        "MobileNetV2 fine-tuned on the NIH malaria cell image dataset from "
        "Kaggle (27,558 single-cell images)."
    )
    if metrics:
        st.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
        st.metric("Sensitivity", f"{metrics['sensitivity']:.1%}", help="Infected cells correctly flagged")
        st.metric("Specificity", f"{metrics['specificity']:.1%}", help="Healthy cells correctly cleared")
        st.caption(f"Measured on {metrics['test_images']:,} cell images held out from training.")
    st.warning("Malard is a student demo, not a medical device. Do not use it for diagnosis.")

image = None
upload_tab, sample_tab = st.tabs(["Upload an image", "Try a sample"])

with upload_tab:
    uploaded = st.file_uploader("Cell image", type=["png", "jpg", "jpeg"])
    if uploaded:
        try:
            image = Image.open(uploaded)
            image.load()
        except Exception:
            st.error("That file couldn't be read as an image. Try a PNG or JPG.")
            image = None

with sample_tab:
    if samples:
        columns = st.columns(4)
        for i, path in enumerate(samples):
            with columns[i % 4]:
                st.image(str(path), use_container_width=True)
                if st.button(f"Analyze sample {i + 1}", key=f"sample_{i}", use_container_width=True):
                    st.session_state["sample"] = str(path)
        if not uploaded and st.session_state.get("sample"):
            image = Image.open(st.session_state["sample"])
    else:
        st.info("No sample images are bundled with this model.")

if image is not None:
    probability = predict(image)
    infected = probability >= 0.5

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.image(image, caption="Analyzed image", use_container_width=True)
    with right:
        if infected:
            st.error(f"### {positive_name}\nMalaria parasite likely present.")
        else:
            st.success(f"### {negative_name}\nNo malaria parasite detected.")
        confidence = probability if infected else 1 - probability
        st.write(f"Confidence: **{confidence:.1%}**")
        st.progress(probability, text=f"Probability of infection: {probability:.1%}")
    st.caption(
        "The model only understands single-cell crops like the samples. "
        "Whole blood smears or unrelated photos will give meaningless results."
    )
