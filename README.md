# DFU Ensemble Classifier

Deep learning system for automated classification of **Infection** and **Ischaemia** in Diabetic Foot Ulcer (DFU) images. Uses an ensemble of 5 ResNet18 models with per-task threshold tuning.

**Best Results (Exp7):** Infection F1=0.855, Ischaemia F1=0.824

---

## Overview

Chronic wounds affect millions worldwide, with ~6.5 million patients in the US alone. Diabetic Foot Ulcers are among the most serious — 56% become infected, 20% of those lead to amputation. Patients with DFU and critical ischaemia face a ~40% three-year amputation rate. Timely and accurate assessment of infection and ischaemia is critical to prevent limb loss.

Current manual wound assessment is time-intensive, inconsistent, and dependent on clinician expertise. This project automates DFU classification using deep learning:

- **Infection** — bacterial invasion detected via visual signs (redness, purulent discharge, inflammation)
- **Ischaemia** — inadequate blood supply detected via visual indicators (poor reperfusion, tissue necrosis, gangrenous toes)

A ResNet18 CNN is fine-tuned on the DFU dataset (Goyal et al. 2019) with patient-ID-disjoint splits. Five models are trained with different seeds and ensembled at inference to reduce prediction variance. Decision thresholds are tuned per task to maximise F1 score, compensating for class imbalance (ischaemia has 6:1 negative-to-positive ratio).

### Objectives

1. Classify wounds as infected or non-infected
2. Classify wounds as ischaemic or non-ischaemic
3. Provide a framework for AI-assisted wound assessment in clinical workflows

---

## Dataset & Limitations

The dataset (Goyal et al. 2019) originally contains **5,890 augmented images for infection** and **9,870 for ischaemia**. After removing rotated (`_R*`) and masked (`_M*`) variants and deduplicating by patient ID, only **1,447 unique images per task** remain — a small dataset for deep learning.

Key issues:

- **Low data volume** — 1,012 train images per task is far from ideal for fine-tuning 11M-parameter models
- **Poor image quality** — many images are low-resolution, poorly lit, or contain obstructions
- **Subtle visual differences** — infected vs non-infected and ischaemic vs non-ischaemic wounds often look nearly identical, making classification difficult even for human experts
- **Clinical gold standard requires tests** — in practice, diagnosing infection requires blood tests (WBC, CRP) or wound cultures, and diagnosing ischaemia requires Doppler ultrasound, ankle-brachial pressure index (ABPI), or pulse palpation. Visual inspection alone is insufficient for definitive diagnosis

In medical screening, **false negatives are far more dangerous than false positives** — a missed infection or ischaemia can lead to amputation or sepsis, while a false alarm triggers extra tests but no permanent harm. For this reason, models were saved by **highest recall** during training, prioritising catching positives over avoiding false alarms.

**Best recall:** Infection 0.968 (4 missed out of 125 positives), Ischaemia 0.875 (4 missed out of 32).

---

This project is an **academic proof-of-concept**, not a production-ready clinical tool. The model should **not** be used for real medical decisions. Further improvements would require:

- Larger, higher-quality datasets with confirmed diagnoses
- Multi-modal inputs (combining images with patient history, vitals, lab results)
- Clinical validation trials

---

## Repository Contents

```
├── app.py                       # Streamlit web app
├── models/                      # Pre-trained fp16 weights (5 seeds × 2 tasks)
│   ├── infection_seed{42..46}_fp16.pt
│   └── ischaemia_seed{42..46}_fp16.pt
├── Test Images/                 # 40 labelled test samples (10 per class)
│   ├── infection negative/
│   ├── infection positive/
│   ├── ischaemia negative/
│   └── ischaemia positive/
└── requirements.txt
```
---

## Usage

### Live Demo

Try the app: [dfu-ensemble-classifier.streamlit.app](https://dfu-ensemble-classifier-khh2c3a8946wqh32efkn4h.streamlit.app/)

### Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload foot ulcer image or pick from **40 labelled test samples** (10 per class). App runs ensemble inference (5 models per task) and displays:

- **Assessment** — Infection/Ischaemia prediction with confidence, wound type (1–4), and ✅/❌ ground truth comparison for test samples
- **Suggestive Treatment** — Recommended dressing material, antibiotics, and surgical procedure based on wound type

### Wound Type Matrix

| Type | Infection | Ischaemia |
|:----:|:---------:|:---------:|
| 1 | Positive | Positive |
| 2 | Positive | Negative |
| 3 | Negative | Positive |
| 4 | Negative | Negative |

### Programmatic Inference

```python
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms, models
import numpy as np

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

img = val_tf(Image.open("image.jpg").convert("RGB")).unsqueeze(0)
thresh = {"infection": 0.55, "ischaemia": 0.60}
seeds = [42, 43, 44, 45, 46]

for task in ["infection", "ischaemia"]:
    probs = []
    for seed in seeds:
        m = models.resnet18()
        m.fc = nn.Linear(512, 2)
        m.load_state_dict(torch.load(f"models/{task}_seed{seed}_fp16.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            probs.append(torch.softmax(m(img), 1)[0, 1].item())
    avg = np.mean(probs)
    pred = "Positive" if avg >= thresh[task] else "Negative"
    print(f"{task}: {pred} ({avg:.3f})")
```

## Experiment Results

Threshold tuning was the highest-ROI change — no retraining needed, just moving the decision boundary. Ensemble further improved all metrics by averaging 5 independent models.

| Exp | Change | Infection F1 | Ischaemia F1 |
|-----|--------|:------------:|:------------:|
| 1 | Baseline (random split, t=0.5) | 0.793 | 0.534 |
| 2 | Patient-ID split + threshold tuning ✓ | 0.840 | 0.754 |
| 3 | Freeze backbone ❌ | 0.819 | 0.727 |
| 4 | Dropout(0.5) ❌ | 0.803 | 0.701 |
| 5 | Focal Loss (γ=2.0) ❌ | 0.785 | 0.659 |
| 6 | EfficientNet-B0 ❌ | 0.819 | 0.667 |
| **7** | **5-model ensemble (seeds 42–46) ★** | **0.855** | **0.824** |

### Best Configuration — Exp7

| Task | Accuracy | Precision | Recall | F1 | AUC | Threshold |
|------|:--------:|:---------:|:------:|:--:|:---:|:---------:|
| Infection | 0.813 | 0.766 | **0.968** | **0.855** | **0.901** | ≥ 0.55 |
| Ischaemia | 0.945 | 0.778 | **0.875** | **0.824** | **0.969** | ≥ 0.60 |

Ensemble of 5 ResNet18 models (seeds 42–46) with softmax probability averaging. Only 4 missed infections out of 125 and 4 missed ischaemia out of 32.

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Backbone | ResNet18 (11M params) | EfficientNet-B0 too small; full fine-tune needed for wound features |
| Ensemble | 5 models (seeds 42–46) | Smooths overfitting; recall +2.4%, AUC +4.1% |
| Threshold | Tuned per task (0.55 / 0.60) | Ischaemia 6:1 imbalance suppresses probabilities below 0.5 |
| Loss | CrossEntropy (not Focal) | Focal + balanced sampler over-corrected, flooded FP |
| Regularization | None (no Dropout) | fc layer only 1,026 params; dropout removed too many connections |
| Split | Patient-ID disjoint | Prevents patient-level leakage between train/test |

---

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0 & torchvision ≥ 0.15
- scikit-learn ≥ 1.2
- Pillow ≥ 10.0, numpy ≥ 1.24
- streamlit ≥ 1.28

---

## Citation

```
Goyal, M., Reeves, N.D., Rajbhandari, S., Ahmad, N., Wang, C., Yap, M.H. (2019).
Recognition of Ischaemia and Infection in Diabetic Foot Ulcers: Dataset and Techniques.
Computers in Biology and Medicine, 117, 103616.
```
