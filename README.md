# RoboVision AI – Automated Industrial Vision Dataset Curation and Intelligent Data Auditor

An end-to-end AI/ML engineering pipeline built for the **Augle AI Intern Assignment** combining:
1. **Automated web image curation & zero-shot auto-labeling** (Playwright + Grounding DINO → validated COCO JSON),
2. **Mathematically synchronized OpenCV geometry + custom PyTorch CNN training from scratch** (with TensorBoard scalar and sample image tracking), and
3. **An Agentic RAG Data Auditor** (Sentence Transformers + ChromaDB + Gemini API with deterministic Python tool calling).

---

## 1. Project Introduction

Building reliable computer vision datasets typically requires manual image sourcing, painstaking bounding-box annotation, careful geometric augmentation, custom model iteration, and systematic post-hoc data auditing. **RoboVision AI** automates and connects all three stages into one reproducible pipeline targeting **industrial robotic arms** (`industrial robotic arm`, `robotic gripper`, and `conveyor belt`).

---

## 2. Problem Statement

Given an uncurated web domain of industrial automation imagery:
- Systematically collect **≥150 unique, high-resolution images** without duplicates while recording source attribution.
- Automatically annotate objects using an open-source zero-shot foundation model and export **strictly valid COCO JSON**.
- Implement OpenCV resizing, normalization, and affine augmentations where bounding boxes (and optional masks) transform with **exact mathematical correspondence**.
- Train a **custom CNN architecture from scratch** (no pretrained backbones) using a manual PyTorch training loop, custom loss, LR scheduler, early stopping, and TensorBoard logging.
- Build an **LLM-powered RAG data auditor** with Python function calling capable of answering natural-language queries grounded in real COCO JSON statistics and training metrics.

---

## 3. Project Architecture

```mermaid
flowchart LR
    A["Phase 1: Playwright Scraper<br/>(Bing CC + Wikimedia)"] --> B["SHA-256 & dHash<br/>Deduplication (175 imgs)"]
    B --> C["Grounding DINO<br/>Zero-Shot Detector"]
    C --> D["COCO JSON + Validator<br/>(instances.json: 595 boxes)"]
    D --> E["Phase 2: OpenCV Affine<br/>Geometry Pipeline"]
    E --> F["RoboVisionCOCODataset<br/>(490 train / 105 val crops)"]
    F --> G["Custom RoboVisionCNN<br/>Manual PyTorch Loop + TB"]
    D --> H["Phase 3: RAG Chunking<br/>+ all-MiniLM-L6-v2"]
    G --> H
    H --> I["ChromaDB Vector Store<br/>(22 semantic chunks)"]
    I --> J["Gemini LLM + 5 Python<br/>Analytical Tools"]
```

---

## 4. Technology Stack

| Component | Technology | Pinned Version |
|---|---|---|
| Language | Python | `3.11.9` |
| Browser Automation | Playwright (Chromium) | `1.49.1` |
| Zero-Shot Vision Model | `IDEA-Research/grounding-dino-tiny` via `transformers` | `4.44.2` |
| Image Processing & Geometry | OpenCV (`opencv-python`), Pillow, NumPy | `4.10.0.84`, `10.4.0`, `1.26.4` |
| Deep Learning Framework | PyTorch + TorchVision (CUDA 11.7) | `2.0.1+cu117`, `0.15.2+cu117` |
| Experiment Tracking | TensorBoard | `2.17.1` |
| Embeddings & Vector DB | `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB | `3.1.1`, `0.5.23` |
| Agentic LLM SDK | Google GenAI (`google-genai`) | `3.7.0` |
| Config & Testing | `python-dotenv`, `pytest` | `1.0.1`, `8.3.3` |

---

## 5. Project Folder Structure

```text
Augle_AI_Assignment/
├── data/
│   ├── images/                     # 175 curated unique high-res images
│   ├── annotations/
│   │   ├── instances.json          # Validated COCO JSON (175 imgs, 595 boxes)
│   │   └── image_sources.json      # Source URLs, SHA-256, dHash metadata
│   └── processed/                  # OpenCV affine-augmented visual previews
├── models/
│   ├── best_robovision_cnn.pt      # Best validation-loss checkpoint (Epoch 9)
│   └── last_robovision_cnn.pt      # Final epoch checkpoint (Epoch 15)
├── outputs/
│   ├── coco_validation_report.json # Automated COCO schema verification report
│   ├── training_metrics.json       # Complete per-epoch & per-class metrics
│   ├── auditor_demo_log.json       # Logged Phase 3 tool-calling demo outputs
│   └── chroma_db/                  # Persistent ChromaDB vector store
├── runs/                           # TensorBoard event files (scalars + images)
├── tests/
│   ├── test_phase1.py              # Geometry, mask, dedup, COCO schema tests
│   ├── test_phase2.py              # Dataset split, CNN, loss, training tests
│   └── test_phase3.py              # Analytical tools, RAG, tool-calling tests
├── collect_and_annotate.py         # Phase 1: Playwright + Grounding DINO + COCO
├── dataset.py                      # OpenCV affine geometry + PyTorch Dataset
├── train.py                        # Phase 2: Custom CNN + manual training loop
├── llm_auditor.py                  # Phase 3: ChromaDB RAG + Gemini tool calling
├── requirements.txt                # Exact pinned package versions
├── pytest.ini                      # Pytest path configuration
├── .env.example                    # Environment variable template
└── .gitignore                      # Excludes .env, .venv, large binaries/caches
```

---

## 6. Installation Instructions

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install exact pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Install Playwright Chromium browser
playwright install chromium
```

> **Hardware Note:** Verified on Windows with **Python 3.11.9** and **NVIDIA GeForce GTX 1650 (4 GB VRAM, Driver 516.40 / CUDA 11.7)**. If running without an NVIDIA GPU, install CPU PyTorch wheels instead of `cu117`; all scripts automatically fall back to `cpu`.

---

## 7. Environment Configuration

Copy `.env.example` to `.env` and add your Gemini API key (never commit `.env` to Git):

```powershell
Copy-Item .env.example .env
```

Contents of `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

---

## 8. Image Collection Instructions

`collect_and_annotate.py` launches headless Playwright Chromium across Creative Commons large-image queries (`filterui:license-L2_L3_L4_L5_L6_L7`) and Wikimedia Commons robotics categories, filtering out watermarked stock domains (`shutterstock`, `istockphoto`, `gettyimages`, `alamy`, `dreamstime`, `123rf`, `depositphotos`, `vecteezy`, `stock.adobe`, `freepik`).

Deduplication & quality controls:
- **Resolution Gate:** Minimum `480x320` pixels; valid RGB decoding via OpenCV.
- **Exact Deduplication:** `SHA-256` digest check on raw bytes.
- **Perceptual Deduplication:** 64-bit difference hash (`dHash`, Hamming distance `<= 5`).
- **Source Tracking:** Saves original image URL, source page, SHA-256, and dHash to `data/annotations/image_sources.json`.

Run collection + annotation + validation end-to-end:
```powershell
python collect_and_annotate.py --target-images 175 --max-candidates 450
```

---

## 9. Annotation Instructions

`collect_and_annotate.py` loads `IDEA-Research/grounding-dino-tiny` (`transformers`) with the multi-object prompt:
`"industrial robotic arm. robotic gripper. conveyor belt."` (`box_threshold=0.28`, `text_threshold=0.25`, fallback `0.20`, classwise NMS IoU `0.65`).

To re-run annotation or validation alone on already-collected images:
```powershell
python collect_and_annotate.py --annotate-only
python collect_and_annotate.py --validate-only
```

---

## 10. COCO JSON Example

Excerpt from the generated and validated `data/annotations/instances.json`:

```json
{
  "info": {
    "description": "RoboVision AI - Industrial Robotic Arm Dataset",
    "version": "1.0",
    "year": 2026,
    "contributor": "Augle AI Intern Assignment Pipeline",
    "date_created": "2026-12-03T08:45:28Z",
    "zero_shot_model": "IDEA-Research/grounding-dino-tiny"
  },
  "categories": [
    {"id": 1, "name": "industrial robotic arm", "supercategory": "robotics"},
    {"id": 2, "name": "robotic gripper", "supercategory": "robotics"},
    {"id": 3, "name": "conveyor belt", "supercategory": "industrial_equipment"}
  ],
  "images": [
    {
      "id": 1,
      "file_name": "robo_0001.jpg",
      "width": 3024,
      "height": 4032,
      "flickr_url": "https://upload.wikimedia.org/wikipedia/commons/0/0e/KUKA_industrial_robotic_arm_performing_%22The_Beach%22_by_Roy_Nachum_-_08.jpg",
      "coco_url": "https://commons.wikimedia.org/w/index.php?search=industrial+robotic+arm&title=Special:MediaSearch&type=image"
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 3,
      "bbox": [7.58, 2146.12, 3007.13, 1868.96],
      "area": 5620182.8,
      "iscrowd": 0,
      "segmentation": [],
      "score": 0.5175
    }
  ]
}
```

---

## 11. Preprocessing Explanation

All OpenCV geometric and photometric logic lives in `dataset.py` (`GeometryTransformPipeline`):
1. **Single-Pass Matrix Composition:** Rather than warping images repeatedly (which degrades sharpness), `GeometryTransformPipeline` composes a single `3x3` homogeneous affine matrix:
   $$M_{\text{total}} = M_{\text{translate}} \cdot M_{\text{shear}} \cdot M_{\text{rot/scale}} \cdot M_{\text{hflip}} \cdot M_{\text{letterbox}}$$
2. **Synchronized Bounding-Box Projection:** For every COCO box `[x, y, w, h]`, all 4 corner points `(x, y), (x+w, y), (x, y+h), (x+w, y+h)` are multiplied by `M_total[:2, :]`. The axis-aligned enclosing box `[x_min, y_min, x_max - x_min, y_max - y_min]` is clipped strictly to `[0, out_w] × [0, out_h]`, and boxes whose post-clipping visibility falls below `20%` or size falls below `4 px` are filtered out.
3. **Mask Synchronization:** `transform_masks_affine` applies the identical `M_total[:2, :]` via `cv2.warpAffine(..., flags=cv2.INTER_NEAREST)`.
4. **Photometric & Normalization:** Mild brightness/contrast jitter (`±15%`) followed by channel normalization using ImageNet mean/std (`(0.485, 0.456, 0.406)` / `(0.229, 0.224, 0.225)`).

---

## 12. CNN Architecture Explanation

### Task Scope Clarification
`RoboVisionCNN` is a **bounding-box crop classifier**, **not** a trained object detector. During training and validation, `RoboVisionCOCODataset` extracts object crops (with `8%` context padding) from affine-transformed images and resizes them to `128x128` RGB tensors to classify each crop into one of the 3 industrial categories (`industrial robotic arm`, `robotic gripper`, `conveyor belt`).

### Custom Architecture (`train.py`)
Built entirely from scratch without pretrained weights or off-the-shelf backbones (`2,421,795` trainable parameters):

| Layer / Stage | Specification | Output Shape | Design Rationale |
|---|---|---|---|
| **Stem** | `Conv2d(3→32, 3x3)` + BN + ReLU + `MaxPool2d(2)` | `32 × 64 × 64` | Captures low-level metallic edges/contours and reduces spatial size 2× quickly. |
| **Stage 1** | `ResidualConvBlock(32→64, stride=2, drop=0.05)` | `64 × 32 × 32` | Two `3x3` convs + `1x1` projection shortcut learn joint/gripper sub-parts. |
| **Stage 2** | `ResidualConvBlock(64→128, stride=2, drop=0.05)` | `128 × 16 × 16` | Expands receptive field for articulated arm links and belt textures. |
| **Stage 3** | `ResidualConvBlock(128→256, stride=2, drop=0.10)` | `256 × 8 × 8` | High-level semantic feature maps; 2D dropout regularizes 490-crop dataset. |
| **Stage 4** | `ResidualConvBlock(256→256, stride=1, drop=0.10)` | `256 × 8 × 8` | Identity skip connection refines features without shrinking `8×8` resolution. |
| **Head** | `AdaptiveAvgPool2d(1)` → `Drop(0.35)` → `Linear(256,128)` → `Drop(0.20)` → `Linear(128,3)` | `3` logits | Global average pooling eliminates huge dense layers and reduces overfitting. |

- **Depth & Kernel Sizes:** 4 residual stages (9 conv layers + 2 linear layers) using `3x3` kernels maximize non-linear expressiveness per parameter while keeping `128×128` crops computationally lightweight on 4 GB VRAM.
- **Skip Connections:** Identity and `1×1` strided projection shortcuts prevent gradient vanishing and stabilize optimization across all 9 conv layers.

---

## 13. Training Procedure

`train.py` implements a manual PyTorch loop (no Trainer wrappers):
- **Leakage-Free Split:** Grouped strictly by `image_id` (`140` train images = `490` crops; `35` val images = `105` crops).
- **Custom Loss:** `FocalClassBalancedLoss(gamma=2.0, label_smoothing=0.05)` weighted by inverse class frequencies (`[1.206, 0.775, 1.019]`) to counter COCO annotation imbalance.
- **Optimizer & Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=20, eta_min=1e-5)` + gradient norm clipping (`2.0`).
- **Early Stopping & Reproducibility:** `patience=6` monitoring `val_loss`, deterministic seeds (`seed=42`).

Run training:
```powershell
python train.py --epochs 20 --batch-size 16 --patience 6
```

---

## 14. Evaluation Metrics

Tracked per epoch in `outputs/training_metrics.json`:
- **Training & Validation Focal Loss**
- **Training & Validation Accuracy**
- **Validation Macro-F1** and **Per-Class Precision / Recall / F1**

Observed run summary (`NVIDIA GeForce GTX 1650`, `529.54s`):
- **Epochs Completed:** `15 / 20` (Early stopping triggered at Epoch 15)
- **Best Validation Loss:** `0.4885` at **Epoch 9** (`val_accuracy=0.3524`, `val_macro_f1=0.2952`)
- **Final Epoch (Epoch 15) Validation Metrics:** `val_loss=0.4909`, `val_accuracy=0.4286`, `val_macro_f1=0.3955`, `train_loss=0.4039`, `train_accuracy=0.4531`

---

## 15. TensorBoard Instructions

Launch TensorBoard to inspect scalar curves (`Loss/*`, `Accuracy/*`, `Metrics/val_macro_f1`, `Hyperparams/learning_rate`) and epoch-level image grids (`Samples/augmented_cnn_crops`, `Samples/affine_transformed_scenes_with_bboxes`):

```powershell
tensorboard --logdir runs
```
Then open `http://localhost:6006` in your browser.

---

## 16. RAG Architecture

`llm_auditor.py` builds a Retrieval-Augmented Generation + Tool-Calling audit agent:
1. **Ingestion & Chunking (`build_audit_chunks`):** Parses `data/annotations/instances.json`, `outputs/coco_validation_report.json`, and `outputs/training_metrics.json` into `22` semantic chunks (dataset overview, class distribution, per-category area summaries, grouped per-image annotation logs, and training history).
2. **Embedding & Storage (`VectorAuditIndex`):** Embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` into a persistent `ChromaDB` collection (`outputs/chroma_db`).
3. **Retrieval & Grounded Generation:** Top-k semantic chunks are injected into the Gemini system/user context alongside 5 deterministic Python tools. When `GEMINI_API_KEY` is omitted, the auditor switches transparently to `offline_tool_router` mode without fabricating LLM text.

---

## 17. Python Tool-Calling Demonstrations

Five deterministic Python tools are exposed in `DatasetAuditorTools`:
- `get_dataset_statistics()`
- `calculate_bbox_areas(category_name=None)`
- `detect_small_boxes(area_threshold_px=2500.0, area_ratio_threshold=0.015, limit=15)`
- `get_class_distribution()`
- `get_training_metrics()`

Run the interactive auditor or automated 3-scenario demo:
```powershell
python llm_auditor.py --rebuild-index --demo
python llm_auditor.py --query "Find suspiciously small bounding boxes in my dataset."
python llm_auditor.py
```

---

## 18. Actual Sample Outputs (Observed End-to-End Run)

### Phase 1 Log Excerpt
```text
2026-12-03 14:11:14,082 | INFO | collect_and_annotate | Collected 568 unique candidate image URLs.
2026-12-03 14:11:56,159 | INFO | collect_and_annotate | Total curated unique images in data\images: 175
2026-12-03 14:11:57,178 | INFO | collect_and_annotate | Loading Grounding DINO (IDEA-Research/grounding-dino-tiny) on device: cuda
2026-12-03 14:15:28,396 | INFO | collect_and_annotate | Annotated 175/175 images (595 total annotations).
2026-12-03 14:15:35,831 | INFO | collect_and_annotate | COCO JSON validation PASSED: {'valid': True, 'num_images': 175, 'num_annotated_images': 175, 'num_annotations': 595, 'category_counts': {'industrial robotic arm': 160, 'robotic gripper': 246, 'conveyor belt': 189}}
2026-12-03 14:15:37,575 | INFO | collect_and_annotate | Exported 8 OpenCV affine-augmented preview images to data\processed
```

### Phase 2 Log Excerpt
```text
2026-12-03 14:18:25,182 | INFO | train | Training RoboVisionCNN on device: cuda
2026-12-03 14:18:25,198 | INFO | train | Dataset split | Train crops: 490 (140 imgs) | Val crops: 105 (35 imgs)
2026-12-03 14:18:25,331 | INFO | train | Model parameters: 2421795 total (2421795 trainable)
2026-12-03 14:19:13,333 | INFO | train | Epoch 01/20 | lr=0.001000 | train_loss=0.5468 acc=0.349 | val_loss=0.5134 acc=0.381 f1=0.332 [BEST]
2026-12-03 14:23:49,612 | INFO | train | Epoch 09/20 | lr=0.000658 | train_loss=0.4378 acc=0.416 | val_loss=0.4885 acc=0.352 f1=0.295 [BEST]
2026-12-03 14:27:14,127 | INFO | train | Epoch 15/20 | lr=0.000214 | train_loss=0.4039 acc=0.453 | val_loss=0.4909 acc=0.429 f1=0.396
2026-12-03 14:27:14,127 | INFO | train | Early stopping triggered at epoch 15 (best val_loss=0.4885 at epoch 9).
2026-12-03 14:27:14,889 | INFO | train | Training complete in 529.54s. Metrics saved to outputs\training_metrics.json
```

### Phase 3 Auditor Output Excerpt (`outputs/auditor_demo_log.json`)
- **Scenario 1 (`"Find suspiciously small bounding boxes in my dataset."` → `detect_small_boxes()`):**
  Flagged `32` boxes (`5.38%` of dataset: `26` `robotic gripper`, `4` `conveyor belt`, `2` `industrial robotic arm`). Smallest flagged box: `annotation_id=10` in `robo_0004.jpg` (`1280x738`), category `robotic gripper`, bbox `[206.03, 342.37, 52.61, 44.72]`, area `2352.72 px²` (`0.2491%` coverage, confidence `0.2911`).
- **Scenario 2 (`"Which category has the most annotations?"` → `get_class_distribution()`):**
  Majority category: `robotic gripper` (`246` annotations, `41.34%`), followed by `conveyor belt` (`189`, `31.76%`) and `industrial robotic arm` (`160`, `26.89%`); imbalance ratio `1.538`.

### Automated Test Suite (`pytest -v`)
```text
14 passed, 54 warnings in 36.84s
```
All unit and integration tests across `tests/test_phase1.py` (7 tests), `tests/test_phase2.py` (4 tests), and `tests/test_phase3.py` (3 tests) passed.

---

## 19. Limitations

1. **Zero-Shot Label Noise:** Grounding DINO occasionally over-generalizes `"robotic gripper"` to whole arms or labels flat studio floors as `"conveyor belt"`, which limits crop classification accuracy (`~42.9%` max val accuracy) without human-in-the-loop label review.
2. **Crop Classifier vs. Detector:** `RoboVisionCNN` classifies ground-truth/pseudo-labeled object crops rather than regressing bounding boxes from full scenes.
3. **Offline Auditor Mode Without Key:** In environments without `GEMINI_API_KEY` set in `.env`, `llm_auditor.py` runs ChromaDB retrieval + deterministic Python tools in `offline_tool_router` mode rather than invoking live Gemini LLM synthesis (Gemini tool-calling integration is verified via unit test mock and ready as soon as `GEMINI_API_KEY` is provided).

---

## 20. Future Improvements

1. Add **SAM (`segment-anything`)** mask refinement inside `collect_and_annotate.py` to populate `segmentation` polygons alongside bounding boxes.
2. Upgrade Phase 2 into a **custom single-stage detector head** (multi-scale FPN + CIoU/GIoU box regression loss) trained from scratch.
3. Add a confidence/IoU human-review filter in `llm_auditor.py` that flags noisy Grounding DINO pseudo-labels for active learning re-annotation.

---

## Private GitHub Submission Instructions

1. Create a **Private** repository named `RoboVision-AI` on GitHub (do **not** initialize with README or `.gitignore`).
2. Initialize Git locally, verify `.env` and `data/images/` are ignored, and push:
   ```powershell
   git init
   git add .
   git status   # Confirm .env, .venv/, and large raw binaries are excluded
   git commit -m "Complete RoboVision AI end-to-end pipeline"
   git branch -M main
   git remote add origin https://github.com/<your-username>/RoboVision-AI.git
   git push -u origin main
   ```
3. On GitHub → **Settings → Collaborators** → invite the Augle AI reviewer account/email before **4 December 2026, 1:00 PM IST**.
