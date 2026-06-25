import streamlit as st
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms, models
import numpy as np
import os

st.set_page_config(page_title="DFU Classifier", layout="centered")
st.title("Diabetic Foot Ulcer Classifier")
st.markdown("Predicts **Infection** and **Ischaemia** from foot ulcer image.")

DEVICE = "cpu"
SEEDS = [42, 43, 44, 45, 46]
THRESHOLDS = {"infection": 0.55, "ischaemia": 0.60}

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@st.cache_resource
def load_models():
    models_dict = {}
    for task in ["infection", "ischaemia"]:
        task_models = []
        for seed in SEEDS:
            path = f"models/{task}_seed{seed}_fp16.pt"
            if not os.path.exists(path):
                st.error(f"Missing model: {path}")
                return None
            m = models.resnet18()
            m.fc = nn.Linear(512, 2)
            m.load_state_dict(torch.load(path, map_location=DEVICE))
            m.to(DEVICE).eval()
            task_models.append(m)
        models_dict[task] = task_models
    return models_dict

models_dict = load_models()
if models_dict is None:
    st.stop()

uploaded = st.file_uploader("Choose a foot ulcer image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, width=300)
    img_t = val_tf(img).unsqueeze(0).to(DEVICE)

    st.subheader("Results")
    for task in ["infection", "ischaemia"]:
        probs = []
        for m in models_dict[task]:
            with torch.no_grad():
                p = torch.softmax(m(img_t), 1)[0, 1].item()
                probs.append(p)
        avg_prob = np.mean(probs)
        pred = "Positive" if avg_prob >= THRESHOLDS[task] else "Negative"
        st.markdown(f"**{task.capitalize()}**: {pred} (confidence: {avg_prob:.3f})")
