import streamlit as st
from transformers import pipeline

MODEL_ID = "snehmehta1816/signal-desk-distilbert"
DEFAULT_THRESHOLD = 0.85

st.set_page_config(page_title="The Signal Desk", page_icon="📡", layout="centered")

@st.cache_resource(show_spinner="Loading DistilBERT from Hugging Face Hub...")
def load_classifier():
    return pipeline(
        "text-classification",
        model=MODEL_ID,
        top_k=3,
        device=-1  # Force CPU inference
    )

classifier = load_classifier()

st.title("📡 The Signal Desk")
st.caption(
    "Routes incoming scientific abstracts into 4 domains and abstains when confidence drops below the threshold."
)

# Sidebar controls for interactive threshold testing
threshold = st.sidebar.slider(
    "Abstention Confidence Threshold (τ)",
    min_value=0.50,
    max_value=0.95,
    value=DEFAULT_THRESHOLD,
    step=0.05,
    help="Predictions with top confidence below τ trigger an 'I don't know' abstention."
)
st.sidebar.markdown(f"**Model:** [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID})")

# Sample presets for one-click testing
SAMPLES = {
    "Custom text...": "",
    "Computer Vision sample": (
        "We propose a masked autoencoder architecture for self-supervised 3D point cloud "
        "segmentation on autonomous driving scenes."
    ),
    "Econometrics sample": (
        "We estimate heterogeneous treatment effects in panel data using double machine learning "
        "with instrumental variables."
    ),
    "Ambiguous / Cross-disciplinary sample": (
        "Diff-Font: Diffusion Model for Robust One-Shot Font Generation across ideographic languages."
    ),
}

choice = st.selectbox("Try a sample abstract or type your own:", list(SAMPLES.keys()))
text_input = st.text_area(
    "Incoming Signal Text",
    value=SAMPLES[choice],
    height=160,
    placeholder="Paste an arXiv title and abstract here..."
)

if st.button("Classify Signal", type="primary"):
    if not text_input.strip():
        st.warning("Please enter some text to classify.")
    else:
        preds = classifier(text_input[:1500])[0]
        top_label = preds[0]["label"]
        top_conf = float(preds[0]["score"])

        st.subheader("Decision")
        if top_conf < threshold:
            st.warning(
                f"**I DON'T KNOW** — Top confidence is **{top_conf:.1%}**, which is below your "
                f"**{threshold:.0%}** threshold. (Closest guess: *{top_label}*)"
            )
        else:
            st.success(f"**ACCEPTED:** {top_label} (**{top_conf:.1%}** confidence)")

        st.subheader("Top 3 Predicted Categories")
        for item in preds:
            score = float(item["score"])
            st.write(f"**{item['label']}** — {score:.2%}")
            st.progress(min(max(score, 0.0), 1.0))