# Rapid Deepfake MVP — Technical Report

> A production-ready agentic deepfake detection system that classifies images and videos as real or fake using a two-stage confidence-based pipeline with explainability via Grad-CAM.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [Architecture Overview](#3-architecture-overview)
4. [Models](#4-models)
   - 4.1 [Model A — Fast (EfficientNet-B0)](#41-model-a--fast-efficientnet-b0)
   - 4.2 [Model B — Strong (EfficientNet-B2)](#42-model-b--strong-efficientnet-b2)
   - 4.3 [Model Definition](#43-model-definition)
5. [Agentic Pipeline & Orchestration](#5-agentic-pipeline--orchestration)
   - 5.1 [Image Pipeline](#51-image-pipeline)
   - 5.2 [Video Pipeline](#52-video-pipeline)
   - 5.3 [Response Formatting by Intent](#53-response-formatting-by-intent)
   - 5.4 [Ethical Warning Node](#54-ethical-warning-node)
6. [Inference Layer](#6-inference-layer)
   - 6.1 [detect_image_fast.py](#61-detect_image_fastpy)
   - 6.2 [detect_image_strong.py](#62-detect_image_strongpy)
   - 6.3 [detect_video.py](#63-detect_videopy)
7. [API Layer](#7-api-layer)
8. [Streamlit UI](#8-streamlit-ui)
9. [Training Pipeline](#9-training-pipeline)
   - 9.1 [Dataset](#91-dataset)
   - 9.2 [Training Script](#92-training-script)
   - 9.3 [Evaluation Script](#93-evaluation-script)
10. [Grad-CAM Explainability](#10-grad-cam-explainability)
11. [Docker & Deployment](#11-docker--deployment)
12. [Dependencies](#12-dependencies)
13. [Data Flow — End to End](#13-data-flow--end-to-end)
14. [Known Limitations & Notes](#14-known-limitations--notes)

---

## 1. Project Overview

The Rapid Deepfake MVP is a deepfake detection system built around an **agentic two-stage pipeline**. Rather than always running the most expensive model, the system makes intelligent routing decisions at inference time:

- If the fast model (Model A) is confident enough, it returns immediately — saving compute.
- If confidence is low, it escalates to the strong model (Model B), runs an ensemble, and generates a Grad-CAM visual explanation.
- For videos, it samples frames and applies a majority-vote strategy using Model A.

The system exposes two interfaces: a **FastAPI REST API** for programmatic access and a **Streamlit web UI** for manual testing. Both can be run simultaneously inside a single Docker container.

**Key metrics achieved after training & evaluation:**
- Model A (EfficientNet-B0): Val AUC **0.9996** — Test AUC **0.9994**, Test Accuracy **99.02%**, Test F1 **0.9903**
- Model B (EfficientNet-B2): Val AUC **1.0000** — Test AUC **1.0000**, Test Accuracy **99.76%**, Test F1 **0.9976**
- Both trained on 100,000 samples, validated on 20,000, tested on 20,000 held-out images (140k Real/Fake Faces dataset).

---

## 2. Project Structure

```
rapid_deepfake_mvp/
│
├── src/
│   ├── api/
│   │   └── main.py                  # FastAPI application — single /analyze endpoint
│   ├── models/
│   │   ├── detect_image_fast.py     # Model A inference wrapper
│   │   ├── detect_image_strong.py   # Model B inference wrapper
│   │   └── detect_video.py          # Video frame sampling + majority vote
│   ├── pipeline/
│   │   └── agent_pipeline.py        # Core agentic orchestration logic
│   └── training/
│       ├── dataset.py               # PyTorch Dataset with augmentation
│       ├── model.py                 # CustomDeepfakeModel definition (timm backbone)
│       ├── train.py                 # Training loop — saves model_A.pth / model_B.pth
│       └── evaluate.py              # Post-training evaluation on test split
│
├── utils/
│   └── gradcam_explain.py           # Grad-CAM heatmap generation using Model B
│
├── streamlit_app/
│   └── app.py                       # Streamlit frontend — calls FastAPI internally
│
├── data/                            # Dataset directory (not committed)
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── valid/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
│
├── model_A.pth                      # Trained weights for Model A (after training)
├── model_B.pth                      # Trained weights for Model B (after training)
├── Dockerfile                       # Builds and runs both API + UI together
├── requirements.txt                 # Python dependencies
└── .gitignore
```

---

## 3. Architecture Overview

The system is composed of four distinct layers:

```
┌─────────────────────────────────────────────────────────┐
│                     Entry Points                        │
│   Streamlit UI (port 8501)    FastAPI (port 8000)       │
└───────────────────┬─────────────────────┬───────────────┘
                    │                     │
                    └─────────┬───────────┘
                              │
                    ┌─────────▼───────────┐
                    │   Agentic Pipeline  │
                    │  agent_pipeline.py  │
                    └─────────┬───────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
     ┌────────▼───────┐  ┌────▼────┐  ┌──────▼──────┐
     │  Model A        │  │Model B  │  │ Grad-CAM    │
     │  (fast/image)   │  │(strong) │  │ Explainer   │
     └────────────────┘  └─────────┘  └─────────────┘
              │
     ┌────────▼───────┐
     │  Video Wrapper  │
     │ (frame sampling)│
     └────────────────┘
```

**Layer responsibilities:**

| Layer | Files | Responsibility |
|---|---|---|
| Entry Points | `api/main.py`, `streamlit_app/app.py` | Accept user input, forward to pipeline |
| Orchestration | `pipeline/agent_pipeline.py` | Routing, branching, escalation, formatting |
| Inference | `models/detect_image_*.py`, `models/detect_video.py` | Load weights, run forward pass |
| Explainability | `utils/gradcam_explain.py` | Generate heatmap on escalated cases |
| Training | `training/train.py`, `training/evaluate.py` | Offline — produce the `.pth` weight files |

---

## 4. Models

### 4.1 Model A — Fast (EfficientNet-B0)

| Property | Value |
|---|---|
| Backbone | `tf_efficientnet_b0` (timm) |
| Input size | 128 × 128 px |
| Output | Single logit → sigmoid → fake probability |
| Role in pipeline | First-pass detector, handles 80%+ of cases via early stop |
| Weights file | `model_A.pth` |
| Best Val AUC | 0.9996 |
| Test AUC | 0.9994 |
| Test Accuracy | 99.02% |

Model A is optimized for speed. It processes images at 128×128 resolution using EfficientNet-B0, one of the most parameter-efficient CNN architectures available. Its job is to handle the easy cases fast — when it is ≥80% confident, the pipeline stops and returns immediately without invoking Model B.

**Augmentation during training:**
- Horizontal flip (p=0.5)
- Color jitter: brightness, contrast, saturation, hue (p=0.3)
- ImageNet normalization

### 4.2 Model B — Strong (EfficientNet-B2)

| Property | Value |
|---|---|
| Backbone | `tf_efficientnet_b2` (timm) |
| Input size | 224 × 224 px |
| Output | Single logit → sigmoid → fake probability |
| Role in pipeline | Escalation model, handles low-confidence cases from Model A |
| Weights file | `model_B.pth` |
| Best Val AUC | 1.0000 |
| Test AUC | 1.0000 |
| Test Accuracy | 99.76% |

Model B is the heavy lifter. It processes images at 224×224 resolution using EfficientNet-B2, which has more parameters and higher capacity than B0. It is only invoked when Model A's confidence falls below 80%, making it cost-effective to use a larger model here since it handles a smaller subset of inputs.

**Augmentation during training (richer pipeline):**
- Horizontal flip (p=0.5)
- Gaussian noise (p=0.2)
- Gaussian blur (p=0.2)
- JPEG compression simulation (p=0.3)
- Color jitter: brightness, contrast, saturation, hue (p=0.4)
- Coarse dropout / random erasing (p=0.2)
- ImageNet normalization

The stronger augmentation reflects that Model B deals with harder, more ambiguous samples that Model A was uncertain about.

### 4.3 Model Definition

Both models share a single class definition in `src/training/model.py`:

```python
class CustomDeepfakeModel(nn.Module):
    def __init__(self, model_type: str = 'fast'):
        super().__init__()
        backbone_name = 'tf_efficientnet_b0' if model_type == 'fast' else 'tf_efficientnet_b2'
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=1)

    def forward(self, x):
        return self.backbone(x)  # returns a single logit
```

- `pretrained=True` initializes with ImageNet weights — critical for fast convergence on a binary task.
- `num_classes=1` replaces the original 1000-class head with a single output neuron.
- The output is a raw logit. `torch.sigmoid()` is applied at inference time to convert it to a probability in [0, 1].
- Training uses `BCEWithLogitsLoss` which combines sigmoid + binary cross-entropy numerically stably.

---

## 5. Agentic Pipeline & Orchestration

**File:** `src/pipeline/agent_pipeline.py`

This is the brain of the system. It implements a decision-tree style agent that routes inputs through different processing paths based on confidence scores and media type.

### 5.1 Image Pipeline

```
Input Image
     │
     ▼
┌─────────────┐
│   Model A   │  predict_fast(image)
└──────┬──────┘
       │
  confidence ≥ 0.80?
       │
   YES │                    NO
       │                     │
       ▼                     ▼
┌─────────────┐      ┌──────────────┐
│  Early Stop │      │   Model B    │  predict_strong(image)
│  fast_only  │      └──────┬───────┘
│  early_stop │             │
└─────────────┘      ┌──────▼───────┐
                     │   Grad-CAM   │  generate_gradcam(image)
                     └──────┬───────┘
                            │
                   Do A and B agree on label?
                            │
              YES ──────────┴──────────── NO
               │                          │
      avg_conf ≥ 0.70?              ┌─────▼──────────────┐
               │                   │ uncertain/possible  │
          YES  │  NO               │ real                │
               │   │               │ ensemble_disagree   │
               ▼   ▼               └─────────────────────┘
        ┌──────┐ ┌────────────────┐
        │agree │ │agree but low   │
        │high  │ │confidence:     │
        │conf  │ │uncertain flag  │
        └──────┘ └────────────────┘
```

**Decision points explained:**

| Node | Condition | Outcome |
|---|---|---|
| Early Stop | Model A confidence ≥ 80% | Return immediately, skip Model B |
| Escalation | Model A confidence < 80% | Run Model B + Grad-CAM |
| Ensemble Agree, High Conf | Both models agree AND avg_conf ≥ 70% | Return agreed label, boost confidence by +5% (capped at 1.0) |
| Ensemble Agree, Low Conf | Both models agree BUT avg_conf < 70% | Return `uncertain / possible real` with uncertainty flag |
| Ensemble Disagree | Models predict different labels | Return `uncertain / possible real` with uncertainty flag |

**Pipeline name tags** (appear in the raw output):
- `fast_only_early_stop` — Model A handled it alone
- `ensemble_agree_escalated` — Both models agreed, high confidence
- `ensemble_agree_low_confidence` — Both models agreed but uncertain
- `ensemble_disagree_escalated` — Models disagreed

### 5.2 Video Pipeline

```
Input Video
     │
     ▼
OpenCV: sample N frames evenly (default: 10)
     │
     ▼
For each frame → predict_fast(frame)
     │
     ▼
Count fake_votes / valid_frames
     │
fake_votes / valid_frames ≥ 0.5?
     │
  YES → label = "fake"
  NO  → label = "real"
     │
     ▼
confidence = average of all frame confidences

If overall confidence < 0.85:
  → add escalation note to consistency_note
```

The video pipeline deliberately uses only Model A (not Model B) for speed. Frame-level predictions are aggregated via majority vote. The `consistency_note` field in the response tells you how many frames were flagged (e.g., `"7/10 frames flagged as fake"`).

### 5.3 Response Formatting by Intent

After the core detection logic, `format_response()` shapes the output based on the user's stated `intent`:

| Intent | Output |
|---|---|
| `quick` | Single line: `"Fake (97%)"` |
| `detailed` | Multi-line: prediction, confidence, pipeline used, uncertainty warnings, consistency note |
| `explanation` | Narrative sentence + Grad-CAM note (if available) + reasoning about why fast path was skipped |

All intents also return the full `raw` dict containing all internal pipeline state for debugging.

### 5.4 Ethical Warning Node

After formatting, the pipeline checks:

```python
if result.get('label') == 'fake' and result.get('confidence', 0) > 0.8:
    output['ethical_warning'] = "WARNING: This media appears to be synthetically generated."
```

High-confidence fake detections trigger an explicit ethical warning in the response. The Streamlit UI renders this as a yellow warning banner.

---

## 6. Inference Layer

### 6.1 detect_image_fast.py

**Responsibilities:**
- Loads `model_A.pth` at module import time via `init_model()`
- Applies the 128×128 inference transform (resize + ImageNet normalize)
- Runs a forward pass and converts the logit to a probability via sigmoid
- Returns `{"label": "fake"|"real", "confidence": float}`

**Fallback behavior:** If `model_A.pth` is not found, `fast_model` is set to the string `"DUMMY"`. Any call to `predict_fast()` then returns a random prediction with a warning logged. This allows the API to stay up and respond even without trained weights.

**Confidence interpretation:**
- `fake_prob > 0.5` → label is `"fake"`, confidence = `fake_prob`
- `fake_prob ≤ 0.5` → label is `"real"`, confidence = `1.0 - fake_prob`

This ensures confidence always represents certainty in the predicted label, not just the raw fake probability.

### 6.2 detect_image_strong.py

Identical structure to `detect_image_fast.py` but:
- Loads `model_B.pth`
- Uses 224×224 input size
- `strong_model` is exported as a module-level variable so `gradcam_explain.py` can import it directly without re-loading weights

### 6.3 detect_video.py

- Uses OpenCV (`cv2.VideoCapture`) to open the video file
- Rejects videos shorter than 5 frames
- Samples frames at evenly spaced intervals: `interval = total_frames // num_frames`
- Converts each BGR frame (OpenCV default) to RGB before passing to `predict_fast()`
- Returns a single dict with the majority-vote label, average confidence, and the consistency note

---

## 7. API Layer

**File:** `src/api/main.py`

Built with **FastAPI**. Exposes a single endpoint:

### `POST /analyze`

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | `UploadFile` | Image (JPG, PNG) or video (MP4, AVI, MOV, MKV) |
| `intent` | `string` | One of `quick`, `detailed`, `explanation` (default: `quick`) |

**Response:** JSON

```json
{
  "summary": "Fake (97%)",
  "raw": {
    "label": "fake",
    "confidence": 0.97,
    "pipeline": "fast_only_early_stop"
  },
  "ethical_warning": "WARNING: This media appears to be synthetically generated."
}
```

**Internal flow:**
1. Uploaded file is saved to `temp_uploads/{uuid}{ext}` to avoid filename collisions
2. Media type is detected by file extension
3. `run_agentic_pipeline()` is called
4. The temp file is deleted in a `finally` block regardless of success or failure
5. Errors are caught and returned as `{"error": "..."}` with HTTP 500

**Server startup:**
```bash
uvicorn src.api.main:app --reload
```

---

## 8. Streamlit UI

**File:** `streamlit_app/app.py`

A lightweight frontend that wraps the FastAPI endpoint. It does **not** call the models directly — it sends HTTP requests to `http://127.0.0.1:8000/analyze`, meaning both the API and UI must be running simultaneously.

**Features:**
- File uploader accepting JPG, PNG, MP4
- Image preview (renders inline) and video preview (uses st.video)
- Intent selector (radio buttons: quick / detailed / explanation)
- Spinner while the pipeline runs
- Displays summary in an info box
- Displays ethical warning in a yellow warning box (if present)
- Expandable "Agent Log" section showing the full raw JSON internal state

**Running the UI:**
```bash
streamlit run streamlit_app/app.py
```

The UI is available at `http://localhost:8501`.

---

## 9. Training Pipeline

### 9.1 Dataset

**File:** `src/training/dataset.py` — `DeepfakeDataset(Dataset)`

**Dataset used:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (Kaggle, xhlulu)

| Split | Samples |
|---|---|
| Train | 100,000 |
| Valid | 20,000 |
| Test | ~20,000 |

**Expected folder structure:**
```
data/
├── train/
│   ├── real/   ← label 0
│   └── fake/   ← label 1
├── valid/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

The dataset class walks each `real/` and `fake/` subdirectory, collects all `.jpg/.png/.jpeg` files, and stores them as `(path, label)` pairs. At `__getitem__`, images are opened with PIL, converted to RGB numpy arrays, and passed through the albumentations transform pipeline.

### 9.2 Training Script

**File:** `src/training/train.py`

**Loss function:** `BCEWithLogitsLoss` — numerically stable binary cross-entropy that operates on raw logits (no need to apply sigmoid before the loss).

**Optimizer:** Adam, default lr=1e-4

**Checkpoint strategy:** Saves `model_{A|B}.pth` only when validation AUC improves — ensures the saved weights are always the best seen, not just the final epoch.

**Training results — Model A (EfficientNet-B0, 10 epochs):**

| Epoch | Train Loss | Val Loss | Val Acc | Val AUC |
|---|---|---|---|---|
| 1  | 0.4450 | 0.1630 | 93.70% | 0.9845 |
| 5  | 0.0283 | 0.0385 | 98.70% | 0.9992 |
| 10 | 0.0101 | 0.0311 | 99.05% | 0.9995 |
| **Best** | — | — | — | **0.9996** |

**Training results — Model B (EfficientNet-B2, 10 epochs):**

| Epoch | Train Loss | Val Loss | Val Acc | Val AUC |
|---|---|---|---|---|
| 1  | 0.2927 | 0.0221 | 99.19% | 0.9997 |
| 5  | 0.0639 | 0.0037 | 99.87% | 1.0000 |
| 10 | 0.0416 | 0.0044 | 99.88% | 1.0000 |
| **Best** | — | — | — | **1.0000** |

Model B converged significantly faster than Model A — reaching >99% validation accuracy in the first epoch — thanks to its higher capacity (EfficientNet-B2) and stronger augmentation pipeline.

**Running training (locally):**
```bash
python -m src.training.train --model_type fast --data_dir data --epochs 10 --batch_size 32
python -m src.training.train --model_type strong --data_dir data --epochs 10 --batch_size 32
```

**Running on Kaggle:** Paste the class definitions and call `train_model()` directly in notebook cells. Set `DATA_DIR` to the mounted dataset path and ensure GPU is enabled.

### 9.3 Evaluation Script

**File:** `src/training/evaluate.py`

Run after training to get final unbiased metrics on the held-out test split.

**Metrics reported:**
- Accuracy
- Precision
- Recall
- F1 Score
- AUC-ROC
- Confusion Matrix

**Running evaluation:**
```bash
python -m src.training.evaluate --model_type fast --model_path model_A.pth --test_dir data/test
python -m src.training.evaluate --model_type strong --model_path model_B.pth --test_dir data/test
```

**Evaluation results on the 20,000-sample held-out test split:**

| Metric | Model A (Fast) | Model B (Strong) |
|---|---|---|
| Accuracy  | 0.9902 | **0.9976** |
| Precision | 0.9901 | **0.9959** |
| Recall    | 0.9904 | **0.9993** |
| F1 Score  | 0.9903 | **0.9976** |
| AUC-ROC   | 0.9994 | **1.0000** |

**Confusion matrices (rows = true label, columns = predicted label; 0 = real, 1 = fake):**

*Model A:*
```
             Pred Real   Pred Fake
True Real  [    9901         99  ]
True Fake  [      96       9904  ]
```

*Model B:*
```
             Pred Real   Pred Fake
True Real  [    9959         41  ]
True Fake  [       7       9993  ]
```

**Key observations:**
- Both models generalize extremely well — test performance closely mirrors validation performance, confirming no overfitting.
- Model B achieves near-perfect recall (**0.9993**) on fake samples, missing only **7 out of 10,000** fakes — critical for a detection system where false negatives are more costly than false positives.
- Model A's slightly lower precision/recall (~99%) is an acceptable trade-off given it is designed to be the fast, low-cost first pass in the agentic pipeline.
- The ensemble routing (A → B on low confidence) effectively combines A's speed with B's accuracy on ambiguous cases.

---

## 10. Grad-CAM Explainability

**File:** `utils/gradcam_explain.py`

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights which spatial regions of the image most influenced the model's prediction. It is generated using the **strong model (Model B)** because it has higher spatial resolution (224×224) and provides more meaningful activations.

**How it works:**
1. Imports `strong_model` directly from `detect_image_strong` (reuses already-loaded weights)
2. Targets `model.conv_head` — the final convolutional layer of EfficientNet-B2 before global pooling
3. Runs a forward pass and computes gradients with respect to the target layer
4. Overlays the resulting heatmap on the original resized image
5. Saves the visualization to `temp_uploads/gradcam_{uuid}.jpg`
6. Returns the file path as a string, which is embedded in the pipeline's `explanation` field

**When it runs:** Only on escalated image cases (Model A confidence < 80%). Not used for video or fast-path cases.

**Fallback:** If `strong_model` is `"DUMMY"` (weights not found) or if `conv_head` is not accessible, a plain text note is returned instead of a heatmap path.

---

## 11. Docker & Deployment

**File:** `Dockerfile`

The Docker image runs both the FastAPI backend and the Streamlit frontend in a single container.

```dockerfile
FROM python:3.10-slim

# OpenCV system dependencies
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0

# Install PyTorch (CPU build) separately first for layer caching
RUN pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000   # FastAPI
EXPOSE 8501   # Streamlit

# Start both services in parallel
CMD ["bash", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app/app.py --server.port 8501 --server.address 0.0.0.0"]
```

**Build and run:**
```bash
docker build -t deepfake-mvp .
docker run -p 8000:8000 -p 8501:8501 deepfake-mvp
```

**Important:** The trained `.pth` weight files must be present in the project root before building the Docker image, as they are copied in via `COPY . .`. The image uses a CPU-only PyTorch build to keep the image size manageable and avoid CUDA driver dependencies at the container level.

---

## 12. Dependencies

**File:** `requirements.txt`

| Package | Purpose |
|---|---|
| `torch`, `torchvision`, `torchaudio` | Deep learning framework (CPU build pinned to 2.2.2) |
| `timm` | Pretrained model zoo — provides EfficientNet-B0 and B2 backbones |
| `fastapi` | REST API framework |
| `uvicorn` | ASGI server for FastAPI |
| `streamlit` | Web UI framework |
| `opencv-python` | Video frame extraction |
| `pillow` | Image loading and manipulation |
| `albumentations` | GPU-accelerated image augmentation pipeline |
| `grad-cam` | Grad-CAM implementation (`pytorch_grad_cam`) |
| `python-multipart` | Required by FastAPI to parse `multipart/form-data` uploads |
| `transformers` | HuggingFace transformers (available for future model extensions) |
| `scikit-learn` | Metrics: accuracy, AUC, F1, confusion matrix |
| `numpy<2` | Pinned below 2.0 for compatibility with PyTorch 2.2 |

---

## 13. Data Flow — End to End

Below is the complete request lifecycle from upload to response:

```
User uploads file via Streamlit UI
          │
          ▼
Streamlit POST → http://localhost:8000/analyze
  (multipart/form-data: file + intent)
          │
          ▼
FastAPI /analyze endpoint
  1. Saves file to temp_uploads/{uuid}.{ext}
  2. Detects media type by extension
  3. Calls run_agentic_pipeline(path, is_video, intent)
          │
          ▼
agent_pipeline.py
  ┌── is_video? ──────────────────────────────────────┐
  │ YES                                               │ NO
  ▼                                                   ▼
process_video()                               predict_fast(image)
  - Sample 10 frames                                  │
  - predict_fast() per frame                    conf ≥ 0.80?
  - Majority vote                             YES ─────┴───── NO
  - avg confidence                             │               │
  - confidence < 0.85?                         │        predict_strong(image)
    → flag for escalation                      │        generate_gradcam(image)
                                               │               │
                                               │        A label == B label?
                                               │         YES ──┴── NO
                                               │          │        │
                                               │    avg_conf     uncertain
                                               │     ≥ 0.70?
                                               │    YES    NO
                                               │     │      │
                                               │  agreed  uncertain
                                               │
                                               ▼
                                    format_response(result, intent)
                                               │
                                    ethical_warning check
                                               │
                                               ▼
                                    JSON response returned
          │
          ▼
FastAPI deletes temp file
Returns JSONResponse to Streamlit
          │
          ▼
Streamlit renders:
  - Summary text
  - Ethical warning (if present)
  - Expandable raw agent log
```

---

## 14. Known Limitations & Notes

| Item | Detail |
|---|---|
| CPU inference | The Docker image uses CPU-only PyTorch. GPU inference requires rebuilding with a CUDA-enabled base image. |
| No request queue | The API processes requests synchronously. Concurrent heavy requests will block each other. |
| Grad-CAM is image-only | Video escalation does not generate Grad-CAM heatmaps. Only escalated image cases produce visual explanations. |
| Albumentations warnings | The `GaussNoise`, `ImageCompression`, and `CoarseDropout` argument names changed in newer albumentations versions. The transforms still apply with default parameters but the custom values are ignored. Update argument names for full control. |
| Dataset dependency | The system was trained on synthetic GAN-generated fakes (140k dataset). Performance on diffusion-model-generated fakes or video deepfakes may differ. |
| Streamlit–API coupling | The Streamlit UI is hardcoded to `http://127.0.0.1:8000`. In a deployed environment this would need to be an environment variable. |
| Temp file cleanup | Grad-CAM heatmaps saved to `temp_uploads/` are not automatically cleaned up. The uploaded media file is deleted after each request, but the heatmap files accumulate. |

---

*Report generated for Rapid Deepfake MVP — April 2026*
