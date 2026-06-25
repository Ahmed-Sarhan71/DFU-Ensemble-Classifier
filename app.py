import streamlit as st
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms, models
import numpy as np
import os, glob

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

def predict(img):
    img_t = val_tf(img).unsqueeze(0).to(DEVICE)
    results = {}
    for task in ["infection", "ischaemia"]:
        probs = []
        for m in models_dict[task]:
            with torch.no_grad():
                p = torch.softmax(m(img_t), 1)[0, 1].item()
                probs.append(p)
        avg_prob = np.mean(probs)
        pred = "Positive" if avg_prob >= THRESHOLDS[task] else "Negative"
        results[task] = {"pred": pred, "confidence": avg_prob}
    return results

def parse_ground_truth(folder):
    parts = folder.lower().split()
    gt = {}
    if "infection" in parts:
        gt["infection"] = "Positive" if "positive" in parts else "Negative"
    if "ischaemia" in parts:
        gt["ischaemia"] = "Positive" if "positive" in parts else "Negative"
    return gt

TEST_DIR = "Test Images"
test_samples = []
if os.path.isdir(TEST_DIR):
    for folder in sorted(os.listdir(TEST_DIR)):
        folder_path = os.path.join(TEST_DIR, folder)
        if os.path.isdir(folder_path):
            gt = parse_ground_truth(folder)
            for f in sorted(os.listdir(folder_path)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    test_samples.append({
                        "path": os.path.join(folder_path, f),
                        "name": f,
                        "folder": folder,
                        "gt": gt
                    })

mode = st.radio("Image source", ["Upload", "Test sample"], horizontal=True)

img = None
ground_truth = {}

if mode == "Upload":
    uploaded = st.file_uploader("Choose a foot ulcer image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
else:
    if not test_samples:
        st.warning("No test samples found in Test Images/")
    else:
        options = {f"[{s['folder']}] {s['name']}": s for s in test_samples}
        selected = st.selectbox("Select a test image", list(options.keys()))
        sample = options[selected]
        img = Image.open(sample["path"]).convert("RGB")
        ground_truth = sample["gt"]

TREATMENT = {
    1: {
        "desc": "Infected – Ischaemic wound",
        "dressing": "Foam, Alginate, Hydrofiber, Polymeric membrane",
        "antibiotic": "May or may not based on underlying cause",
        "surgical": "Find & treat underlying cause if necessary"
    },
    2: {
        "desc": "Infected – Non Ischaemic wound",
        "dressing": "Tulle, Hydrogel, Hydrocolloid, Silver dressing",
        "antibiotic": "Yes",
        "surgical": "Debridement may be needed"
    },
    3: {
        "desc": "Non Infected – Ischaemic wound",
        "dressing": "Alginate, Foam, Silver",
        "antibiotic": "Yes",
        "surgical": "Debridement may be needed"
    },
    4: {
        "desc": "Non Infected – Non Ischaemic wound",
        "dressing": "All types except silver, charcoal, special advanced",
        "antibiotic": "No",
        "surgical": "Ready for secondary wound closure. If small, continue dressing till heals"
    }
}

def get_wound_type(inf, isch):
    inf_pos = inf["pred"] == "Positive"
    isch_pos = isch["pred"] == "Positive"
    if inf_pos and isch_pos:
        return 1
    if inf_pos and not isch_pos:
        return 2
    if not inf_pos and isch_pos:
        return 3
    return 4

if img is not None:
    results = predict(img)
    inf = results["infection"]
    isch = results["ischaemia"]
    wt = get_wound_type(inf, isch)
    tx = TREATMENT[wt]

    st.subheader("Assessment")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(img, width=280)
    with col2:
        for task, r in [("Infection", inf), ("Ischaemia", isch)]:
            correct = ""
            task_key = task.lower()
            if task_key in ground_truth:
                match = "✅" if r["pred"] == ground_truth[task_key] else "❌"
                correct = f" {match} (actual: {ground_truth[task_key]})"
            st.markdown(f"**{task}**: {r['pred']} ({r['confidence']:.3f}){correct}")
        st.markdown(f"**Wound Type**: {wt} — {tx['desc']}")

    st.subheader("Suggestive Treatment (Prognosis)")
    st.markdown(f"**Dressing material**: {tx['dressing']}")
    st.markdown(f"**Antibiotic**: {tx['antibiotic']}")
    st.markdown(f"**Surgical procedure**: {tx['surgical']}")
