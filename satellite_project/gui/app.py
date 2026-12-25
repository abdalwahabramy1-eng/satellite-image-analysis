"""Member 7: Streamlit GUI.   streamlit run gui/app.py

Streamlit is not part of the course; it is used only for the interface. All predictions come
from the trained weights through inference/predict.py. If weights or results are missing the
page says so and tells the user which command to run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so that config.py is found

import pandas as pd
import streamlit as st
from PIL import Image

import config
from classification.models import build_classifier
from inference.predict import load_classifier, load_unet, predict_class, predict_mask
from segmentation.model import UNet
from utils import count_parameters
from visualization.overlay import colorize_mask, overlay_mask, pixel_distribution

st.set_page_config(page_title="Satellite Image Analysis", layout="wide")
CLASSIFIER_TITLES = {"basic": "Model A - Basic CNN", "improved": "Model B - Improved CNN"}


@st.cache_resource
def get_classifier(name):
    return load_classifier(name)


@st.cache_resource
def get_unet():
    return load_unet()


def upload_image(key):
    uploaded = st.file_uploader("Upload a satellite image (PNG or JPG)", type=["png", "jpg", "jpeg"], key=key)
    if uploaded is None:
        return None
    try:
        return Image.open(uploaded).convert("RGB")
    except Exception as error:
        st.error(f"This file could not be read as an image: {error}")
        return None


def page_dashboard():
    st.title("Intelligent Satellite Image Analysis System")
    st.write("Two deep learning tasks in one application: **classification** of a whole image "
             "(EuroSAT, 10 land-use classes) and **semantic segmentation** at pixel level (LoveDA, 7 land-cover classes).")
    st.subheader("Status of the trained models")
    rows = [{"model": CLASSIFIER_TITLES[name], "weights file": str(path.relative_to(config.ROOT_DIR)), "found": path.exists()}
            for name, path in config.CLASSIFIER_WEIGHTS.items()]
    rows.append({"model": "U-Net (segmentation)", "weights file": str(config.UNET_WEIGHTS.relative_to(config.ROOT_DIR)),
                 "found": config.UNET_WEIGHTS.exists()})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if not all(row["found"] for row in rows):
        st.warning("Some weights are missing. Follow the README: download the data, then run the training commands.")
    column_a, column_b = st.columns(2)
    column_a.markdown("**Classification classes**\n\n" + ", ".join(config.EUROSAT_CLASSES))
    column_b.markdown("**Segmentation classes**\n\n" + ", ".join(config.SEG_CLASS_NAMES))


def page_classification():
    st.title("Classification")
    choice = st.radio("Model", ["Model A - Basic CNN", "Model B - Improved CNN", "Compare both"], horizontal=True)
    image = upload_image("classification_upload")
    if image is None:
        st.info("Upload an image to start.")
        return
    st.image(image, caption="Original image", width=320)
    if not st.button("Run classification"):
        return
    names = ["basic", "improved"] if choice == "Compare both" else ["basic" if "Basic" in choice else "improved"]
    columns = st.columns(len(names))
    for column, name in zip(columns, names):
        with column:
            st.subheader(CLASSIFIER_TITLES[name])
            try:
                with st.spinner("Predicting..."):
                    result = predict_class(get_classifier(name), image)
            except FileNotFoundError as error:
                st.error(str(error))
                continue
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                continue
            st.metric("Predicted class", result["class_name"])
            st.metric("Confidence", f"{result['confidence']:.1%}")
            probabilities = pd.Series(result["probabilities"]).sort_values(ascending=False)
            st.bar_chart(probabilities)


def page_segmentation():
    st.title("Semantic segmentation")
    image = upload_image("segmentation_upload")
    if image is None:
        st.info("Upload an image to start. The image is resized to the model's tile size.")
        return
    alpha = st.slider("Overlay opacity", 0.1, 0.9, 0.5)
    if not st.button("Run segmentation"):
        return
    try:
        with st.spinner("Segmenting..."):
            result = predict_mask(get_unet(), image)
    except FileNotFoundError as error:
        st.error(str(error))
        return
    except Exception as error:
        st.error(f"Segmentation failed: {error}")
        return
    column_a, column_b, column_c = st.columns(3)
    column_a.image(result["image"], caption="Original (resized)", use_container_width=True)
    column_b.image(colorize_mask(result["mask"]), caption="Predicted mask", use_container_width=True)
    column_c.image(overlay_mask(result["image"], result["mask"], alpha), caption="Overlay", use_container_width=True)
    legend = "".join(
        f"<span style='display:inline-block;width:14px;height:14px;background:rgb{color};margin:0 6px 0 14px'></span>{name}"
        for name, color in zip(config.SEG_CLASS_NAMES, config.SEG_COLORS))
    st.markdown("**Legend** " + legend, unsafe_allow_html=True)
    distribution = pd.DataFrame(pixel_distribution(result["mask"]))
    st.dataframe(distribution, hide_index=True, use_container_width=True)
    st.bar_chart(distribution.set_index("class")["percent"])


def page_model_information():
    st.title("Model information")
    st.markdown("""
**Course concepts used:** `nn.Module`, `nn.Sequential`, `Conv2d`, `MaxPool2d`, `ReLU`, `Flatten`, `Linear`,
`Dropout`, `CrossEntropyLoss`, `Adam` (with `weight_decay`), `Dataset`/`DataLoader`, `ImageFolder`, `transforms.v2`,
`state_dict` saving.  **Not in the course:** `ConvTranspose2d`, `BatchNorm2d`, skip connections (`torch.cat`) in the U-Net,
IoU/Dice/precision/recall/F1/confusion matrix, Streamlit.""")
    for name in config.CLASSIFIER_NAMES:
        model = build_classifier(name)
        with st.expander(f"{CLASSIFIER_TITLES[name]} - {count_parameters(model):,} parameters"):
            st.code(str(model))
    unet = UNet()
    with st.expander(f"U-Net - {count_parameters(unet):,} parameters"):
        st.markdown("Encoder (4 levels) -> bottom -> decoder (4 levels with skip connections) -> 1x1 convolution giving one score per class and pixel.")
        st.code(str(unet))


def page_evaluation():
    st.title("Evaluation and performance")
    st.caption("Everything below is read from files written by the evaluation scripts on the test sets. Nothing is shown if they have not been run.")
    classification_dir, segmentation_dir = config.CLS_RESULTS_DIR, config.SEG_RESULTS_DIR
    tab_classification, tab_segmentation = st.tabs(["Classification", "Segmentation"])
    with tab_classification:
        comparison = classification_dir / "comparison.json"
        if comparison.exists():
            st.dataframe(pd.DataFrame(json.loads(comparison.read_text())).T, use_container_width=True)
        shown = False
        for name in config.CLASSIFIER_NAMES:
            report = classification_dir / f"report_{name}.txt"
            if report.exists():
                shown = True
                st.subheader(CLASSIFIER_TITLES[name])
                st.code(report.read_text())
                for file_name in (f"curves_{name}.png", f"confusion_{name}.png", f"predictions_{name}.png", f"errors_{name}.png"):
                    if (classification_dir / file_name).exists():
                        st.image(str(classification_dir / file_name), use_container_width=True)
        if (classification_dir / "comparison_per_class.png").exists():
            st.image(str(classification_dir / "comparison_per_class.png"), use_container_width=True)
        if not shown:
            st.info("No classification results yet. Run: python -m evaluation.evaluate_classification")
    with tab_segmentation:
        metrics_file = segmentation_dir / "metrics_unet.json"
        if metrics_file.exists():
            metrics = json.loads(metrics_file.read_text())
            column_a, column_b, column_c = st.columns(3)
            column_a.metric("Pixel accuracy", f"{metrics['pixel_accuracy']:.2%}")
            column_b.metric("Mean IoU", f"{metrics['mean_iou']:.4f}")
            column_c.metric("Mean Dice", f"{metrics['mean_dice']:.4f}")
            st.dataframe(pd.DataFrame({"class": config.SEG_CLASS_NAMES, "IoU": metrics["per_class_iou"],
                                       "Dice": metrics["per_class_dice"]}), hide_index=True)
            for file_name in ("curves_unet.png", "per_class_iou_dice.png", "samples_unet.png"):
                if (segmentation_dir / file_name).exists():
                    st.image(str(segmentation_dir / file_name), use_container_width=True)
        else:
            st.info("No segmentation results yet. Run: python -m evaluation.evaluate_segmentation")


PAGES = {"Dashboard": page_dashboard, "Classification": page_classification, "Segmentation": page_segmentation,
         "Model information": page_model_information, "Evaluation and performance": page_evaluation}
selected_page = st.sidebar.radio("Navigation", list(PAGES))
PAGES[selected_page]()
