# TAO: Track Any Anomalous Object — Intelligent Video Analytics for Surveillance

**UROP Final-Year Project | SRM University-AP**  
**Project Title:** *Intelligent Video Analytics for Surveillance: A Critical Review of Methods, Evaluation, and Challenges*  
**Framework:** **TAO – Track Any Anomalous Object** (Zero-Shot Multimodal Anomaly Detection & SAM 2 Tracking)

**Authors:**
- **Shaik Mahaboob Basha**
- **Shaik Afsha Zareen Desai**
- **Jangam Deepthi**

**Faculty Guide:** Dr. Tabiya Manzoor  
**Institution:** SRM University-AP  

---

## 📖 Overview

Conventional video anomaly detection (VAD) systems typically output only **frame-level anomaly scores**, failing to identify *which* object caused an anomaly or track it across time. This project implements, audits, and extends **TAO (Track Any Anomalous Object)** — a **zero-shot, multimodal, object-level** surveillance analytics framework that:

1. Detects anomalous objects **without training or fine-tuning on target anomaly labels**.
2. Combines **appearance (CLIP ViT-B/16)**, **motion (Dense Farneback Optical Flow)**, and **pose (AlphaPose)** modalities.
3. Filters transient false positives via **spatio-temporal persistence ($\ge 3$ consecutive frames, IoU & proximity matching)** and assigns persistent Object IDs.
4. Propagates pixel-level segmentation masks across time using **Meta SAM 2 (Segment Anything Model 2)**.
5. Provides an interactive **two-tab Streamlit Web Application** for both **UCSD Ped2 benchmark inspection** and **universal anomaly detection on arbitrary uploaded videos**.

---

## 🏗️ Five-Stage System Architecture

1. **Stage 1 — Frame Ingestion:** Decodes surveillance video into frames and computes dense Farneback optical flow.
2. **Stage 2 — Multimodal Feature Extraction:** Extracts candidate object proposals (**Detectron2 Mask R-CNN**), semantic appearance embeddings (**OpenAI CLIP ViT-B/16**), human pose features (**AlphaPose**), and motion velocity vectors.
3. **Stage 3 — Zero-Shot Anomaly Scoring:** Scores velocity via a **Gaussian Mixture Model (GMM)** and appearance/pose via **FAISS L2 1-NN** retrieval against a normal reference bank, followed by min-max normalization and 1D Gaussian smoothing (`sigma=3`).
4. **Stage 4 — Spatio-Temporal Filtering:** Enforces persistence across $\ge 3$ consecutive frames using Euclidean center-proximity and IoU matching to assign persistent Object IDs.
5. **Stage 5 — SAM 2 Tracking & Segmentation:** Feeds confirmed bounding boxes and center-point prompts into **Meta SAM 2** (`sam2_hiera_base_plus` / `sam2_hiera_large`) for temporal mask propagation.

---

## 📊 Zero-Shot Quantitative Results (UCSD Ped2)

Evaluated strictly zero-shot across all **12 test sequences (2,010 frames, $240 \times 360$)** after removing ground-truth leakage:

| Evaluation Level | Metric | Result |
| :--- | :--- | :---: |
| **Frame-Level** | Macro AUROC | **65.56%** |
| **Frame-Level** | Micro AUROC | **58.89%** |
| **Frame-Level** | Peak F1 Score | **0.9010** |
| **Frame-Level** | Classification Accuracy | **81.99%** |
| **Object-Level** | TBDC (Track-Based Detection Criterion) | **0.983** |
| **Object-Level** | RBDC (Region-Based Detection Criterion) | **0.983** |
| **Pixel-Level** | Pixel AUROC | **49.96%** |
| **Pixel-Level** | Average Precision (AP) | **1.14%** |
| **Pixel-Level** | AUPRO | **0.94%** |

> **Diagnostic Note:** Object-level localization (`TBDC = 0.983`, `RBDC = 0.983`) is strong on confirmed anomalous tubes, while global pixel-level AP/AUPRO remain a known limitation due to extreme foreground/background pixel imbalance across normal frames.

---

## 🛠️ Key Engineering Fixes & Extensions

- **Eliminated Ground-Truth Leakage:** Removed `if test_dataset.all_gt[i] == 1` in `extract_anomalous_boxes/getbox_ped2.py` and replaced it with calibrated GMM/k-NN scoring.
- **Fixed `_gt` Directory Collision:** Updated `video_dataset.py` and `count_frames.py` to exclude `*_gt` directories during test clip discovery (12 clips instead of 24).
- **CPU Portability for SAM 2 (`patch_sam2_cpu.py`):** Resolved `BFloat16` vs. `Float32` cross-attention dtype mismatches on CPU and removed hardcoded `CUDA_VISIBLE_DEVICES = "5"`.
- **Universal Video Detector (`universal_tao_pipeline.py`):** Added end-to-end processing for arbitrary `.mp4`/`.avi`/`.mov` videos with active-window SAM 2 propagation.
- **Interactive Streamlit Dashboard (`app.py`):**
  - **Tab 1:** UCSD Ped2 Benchmark Visualizer (sequence selector, jump-to-first-anomaly, bounding boxes, SAM 2 masks, per-object score cards).
  - **Tab 2:** Universal Video Anomaly Detector & SAM 2 Tracker (live upload, sensitivity controls, frame-level anomaly score timeline).

---

## 📁 Repository Structure

```text
TAO-main/
├── README.md                                  # Project documentation
├── generate_presentation.py                   # Script generating the 10-slide UROP PPTX
├── TAO_UROP_Final_Presentation.pptx           # Final 10-slide UROP presentation
├── TAO_UROP_Final_Presentation.pdf            # Exported PDF of presentation
├── UROP_Project_Report_Intelligent_Video_Analytics (12).pdf
├── presentation_assets/                       # Visual assets used in the presentation
└── TAO-main/                                  # Core implementation directory
    ├── app.py                                 # Streamlit Web Application (Tabs 1 & 2)
    ├── universal_tao_pipeline.py              # Universal any-video anomaly + SAM 2 pipeline
    ├── run_ped2.py                            # Modular Ped2 runner (--check/--prepare/--inference/--evaluate/--all)
    ├── run_full_pipeline.py                   # Master end-to-end pipeline script
    ├── prepare_ped2.py                        # UCSD Ped2 .tif -> RGB JPEG & clip length prep
    ├── robust_filtering.py                    # Spatio-temporal filtering + SAM 2 tracking
    ├── sam2_inference.py                      # SAM 2 video predictor inference
    ├── patch_sam2_cpu.py                      # CPU dtype compatibility patch for SAM 2
    ├── evaluate_ped2.py                       # Frame-level evaluation & visualization generator
    ├── PED2_VALIDATION_REPORT.md              # Full zero-shot validation report
    ├── configs/ped2.yaml                      # Dataset configuration
    ├── data/count_frames.py                   # Frame counting & cumulative index builder
    ├── extract_anomalous_boxes/               # Multimodal scoring, calibration & box extraction
    │   ├── score_calibration.py               # FAISS 1-NN calibration on normal reference split
    │   ├── getbox_ped2.py                     # Anomalous bounding box extraction
    │   ├── evaluate.py                        # GMM + FAISS scoring & AUC evaluation
    │   └── flows.py                           # Optical flow utilities
    └── Benchmark_Metrics/
        ├── object_level/                      # TBDC & RBDC evaluation scripts
        └── pixel_level/                       # Pixel AUROC, AP, AUPRO evaluation scripts
```

---

## 🚀 Quick Start

### 1. Prerequisites & Checkpoints
Install Python dependencies (`torch`, `streamlit`, `opencv-python`, `scikit-learn`, `scipy`, `faiss-cpu`, `matplotlib`, `pillow`, `sam2`, `python-pptx`).

Download Meta **SAM 2** checkpoints into `checkpoints/`:
- `checkpoints/sam2_hiera_base_plus.pt`
- `checkpoints/sam2_hiera_large.pt`

### 2. Run the Interactive Web Application
```bash
cd TAO-main
streamlit run app.py --server.port 8501
```
Open `http://localhost:8501` in your browser to use **Tab 1 (UCSD Ped2 Visualizer)** and **Tab 2 (Universal Video Anomaly Detector & SAM 2 Tracker)**.

### 3. Run the UCSD Ped2 Benchmark Pipeline
Place the UCSD Anomaly Dataset (`UCSDped2`) in `TAO-main/datasets/UCSD_Anomaly_Dataset.v1p2/UCSDped2`, then run:
```bash
cd TAO-main
python run_ped2.py --all
```

---

## 📚 Reference
Based on **Track Any Anomalous Object: A Granular Video Anomaly Detection Framework** ([arXiv:2506.05175](https://arxiv.org/abs/2506.05175), CVPR 2025).
