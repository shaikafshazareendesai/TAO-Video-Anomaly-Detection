# 📋 TAO (Track Any Anomalous Object) — Implementation Plan for UCSD Ped2 Zero-Shot Validation

**Repository:** PyTorch Implementation of *Track Any Anomalous Object: A Granular Video Anomaly Detection Framework* (CVPR 2025)  
**Target Dataset:** UCSD Ped2 (Strict Zero-Shot Evaluation)  
**Author:** Senior Computer Vision & Machine Learning Engineer  
**Date:** November 2026  

---

## 1. Executive Summary & Objective

The primary objective is to integrate the **UCSD Ped2** benchmark dataset into the existing TAO repository and evaluate whether the pretrained TAO pipeline can detect, localize, segment, and track anomalous objects under a **strict zero-shot evaluation protocol**.

### Constraints:
* **No Training / Fine-Tuning:** The model must NOT be trained, fine-tuned, or optimized on UCSD Ped2. Pretrained weights must be used as-is.
* **No Threshold Peeking:** Test set annotations must NEVER be used to select thresholds, tune scoring formulas, or modify predictions.
* **Reference Normal Data:** The official Ped2 normal training split (`Train001`–`Train016`) is used strictly as normal background reference data for the feature distance memory bank (nearest neighbor retrieval), preserving the standard non-parametric anomaly scoring methodology of TAO without weight updates.
* **Transparent Evaluation:** Distinguish code execution, raw inference, anomaly detection, object localization, and pixel segmentation.

---

## 2. Existing Repository Architecture

The TAO framework consists of an end-to-end 5-stage pipeline:

```mermaid
flowchart TD
    A["Raw Video Sequences<br>(Train001-016, Test001-012)"] --> B["Stage 1: Pre-processing<br>(Frame Extraction + Optical Flow + Bounding Boxes)"]
    B --> C["Stage 2: Feature Extraction<br>(Velocity + Appearance + Pose)"]
    C --> D["Stage 3: Anomaly Scoring & Box Extraction<br>(Distance to Normal Memory Bank)"]
    D --> E["Stage 4: Robust Temporal Association<br>(IoU & Proximity Filtering)"]
    E --> F["Stage 5: SAM 2 Mask Propagation<br>(Pixel-level Segmentation & Tracking)"]
    F --> G["Stage 6: Multi-Level Benchmark Evaluation<br>(Frame AUC, Pixel AUROC/AUPRO, TBDC/RBDC)"]
```

### Detailed Component Inventory:

| Stage | Scripts / Modules | Functionality | Input / Output |
| :--- | :--- | :--- | :--- |
| **Data Ingestion** | `data/extract_frames.py`, `data/count_frames.py`, `setup_real_ped2.py` | Extracts frames, formats directory layout, generates clip length arrays. | Video/TIFF $\to$ `data/ped2/{training,testing}/frames/` |
| **Optical Flow** | `pre_processing/flow.py`, `generate_optical_flows.py` | Computes dense motion vectors $(u, v)$ per frame. | Frames $\to$ `flows/{clip}/*.npy` (shape $240 \times 360 \times 2$) |
| **Object Detection** | `pre_processing/bboxes.py`, precomputed Detectron2 | Generates object candidate proposals per frame. | Frames $\to$ `ped2_bboxes_test.npy`, `ped2_bboxes_train.npy` |
| **Feature Extraction** | `extract_anomalous_boxes/feature_extraction.py` | Extracts CLIP appearance, optical flow velocity, and AlphaPose features. | Bboxes + Flows $\to$ `extracted_features/ped2/{train,test}/` |
| **Scoring & Calibration** | `score_calibration.py`, `evaluate.py`, `getbox_ped2.py` | Computes nearest neighbor distances via FAISS; thresholds anomalous boxes. | Features $\to$ `outputs/getbox_results/video_segment_{k}/` |
| **Robust Filtering** | `robust_filtering.py` | Filters candidate boxes with temporal continuity ($\ge 3$ frames) & assigns `obj_id`. | Box `.pkl` $\to$ Persistent object tracks |
| **SAM 2 Segmentation** | `robust_filtering.py`, `sam2_inference.py` | Prompts SAM 2 predictor with boxes/centers; propagates masks across video. | Frames + Tracks $\to$ `all_video_segments_10.pkl` |
| **Evaluation** | `Benchmark_Metrics/pixel_level/`, `Benchmark_Metrics/object_level/` | Calculates frame AUC, pixel AUROC/AP/AUPRO/F1, and track TBDC/RBDC. | Segmentations + GT $\to$ Quantitative Metrics |
| **Streamlit UI** | `app.py` | Interactive dashboard for benchmark inspection & universal video analysis. | `all_video_segments_10.pkl` $\to$ Web Visualizer |

---

## 3. Discovered Discrepancies, Issues & Required Fixes

During static code inspection and initial dry runs, the following issues were identified across the repository:

### 1. Hardcoded GPU Indices & Environment Variables
* `extract_anomalous_boxes/evaluate.py` line 16 contains: `os.environ["CUDA_VISIBLE_DEVICES"] = "5"`.
* Multiple scripts hardcode `cuda:0` without checking `torch.cuda.is_available()`.
* **Fix:** Replace all hardcoded GPU references with `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` and remove hardcoded environment variable overrides.

### 2. Relative Path Fragility
* Scripts assume execution from their immediate directory (e.g. `cd extract_anomalous_boxes` looking for `'extracted_features/...'` or `'data/'`).
* When called from repository root, scripts crash with `FileNotFoundError`.
* **Fix:** Implement robust path resolution anchored to `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` or central config paths.

### 3. SAM 2 CPU Datatype Mismatch (`BFloat16` vs `Float32`)
* When running SAM 2 on CPU, Meta's `sam2_video_predictor.py` and `sam2_base.py` hardcoded memory offload to `torch.bfloat16`. On CPU PyTorch, matrix multiplications with float32 weights crash with:
  ```text
  RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float
  ```
* **Fix:** Apply dynamic dtype casting so memory features match the backbone dtype on CPU.

### 4. Ground Truth Directory Filter in Tracking
* `robust_filtering.py` iterates over `data/ped2/testing/frames/` and previously crashed when attempting to process ground-truth mask directories ending in `_gt` (e.g., `01_gt/`).
* **Fix:** Explicitly filter out directories ending with `_gt`.

### 5. Incomplete End-to-End Orchestrator
* The repository lacks a single unified CLI entry-point supporting `--check`, `--prepare`, `--inference`, `--evaluate`, and `--all`.
* `run_full_pipeline.py` only covered partial commands and had invalid arguments (e.g. `--num-frames 10`).
* **Fix:** Build a comprehensive `run_ped2.py` driver script adhering strictly to user specifications.

---

## 4. Dataset & Pretrained Weight Inventory

### Dataset Status (UCSD Ped2)
* Source archive: `UCSD_Anomaly_Dataset.tar.gz` (740 MB) from `http://www.svcl.ucsd.edu/projects/anomaly/dataset.html`.
* Extracted directory: `datasets/UCSD_Anomaly_Dataset.v1p2/UCSDped2/`.
* Training sequences: 16 clips (`Train001`–`Train016`), total 2,550 frames ($240 \times 360$ resolution).
* Testing sequences: 12 clips (`Test001`–`Test012`), total 2,010 frames with 12 corresponding ground-truth mask sets (`Test001_gt`–`Test012_gt`).

### Pretrained Checkpoint Status
| Checkpoint | File | Size | Role | Status |
| :--- | :--- | :--- | :--- | :--- |
| **SAM 2 Base+** | `checkpoints/sam2_hiera_base_plus.pt` | 323 MB | Video mask propagation in `robust_filtering.py` | ✅ Verified present |
| **SAM 2 Large** | `checkpoints/sam2_hiera_large.pt` | 898 MB | High-precision video segmentation | ✅ Verified present |
| **CLIP ViT-B/16** | OpenAI CLIP | ~350 MB | Deep appearance representation | ✅ Loaded via `clip` package |
| **Detectron2 Boxes** | `data/ped2/ped2_bboxes_{train,test}.npy` | 1.4 MB | Real object bounding box detections | ✅ Verified present |
| **Dense Flow** | `data/ped2/{training,testing}/flows/` | ~3.8 GB | Dense optical flow fields | ✅ Verified present |
| **Extracted Features** | `extract_anomalous_boxes/extracted_features/ped2/` | ~60 MB | Precomputed velocity, pose, and deep features | ✅ Verified present |

---

## 5. Execution Plan & Implementation Steps

```mermaid
sequenceDiagram
    autonumber
    participant D as prepare_ped2.py
    participant C as configs/ped2.yaml
    participant I as Inference & Filtering
    participant S as SAM 2 Predictor
    participant E as Benchmark Evaluation
    participant V as Visualizer & Reporter

    D->>C: Validate & structure dataset frames into data/ped2/
    C->>I: Provide unified paths & hyperparameters
    I->>I: Compute anomaly scores & extract candidate boxes
    I->>S: Robust temporal filtering -> Feed confirmed object tracks
    S->>S: Propagate pixel masks across video frames
    S->>E: Save all_video_segments_10.pkl
    E->>E: Pixel-level (AUROC, AP, F1) & Object-level (TBDC, RBDC)
    E->>V: Save plots & comparative frames to outputs/ped2/
    V->>V: Compile PED2_VALIDATION_REPORT.md
```

### Step 1: Centralized Configuration (`configs/ped2.yaml`)
Create `configs/ped2.yaml` encapsulating:
* Paths for data, features, checkpoints, and outputs.
* Model architectures (CLIP `ViT-B/16`, SAM 2 Base+/Large configs).
* Hyperparameters for scoring (sigma, weights, distance thresholds, IoU thresholds).
* Evaluation parameters (beta, alpha, num_frames).

### Step 2: Automated Dataset Preparation (`prepare_ped2.py`)
Build `prepare_ped2.py` to:
* Detect and unpack `UCSD_Anomaly_Dataset.tar.gz` or read existing folder.
* Read `.tif` frames, convert to high-quality RGB JPEG preserving original $240 \times 360$ dimensions.
* Mirror the official Ped2 test ground-truth masks.
* Generate `train_clip_lengths.npy` (2,550 frames) and `test_clip_lengths.npy` (2,010 frames).
* Verify zero corrupted or unreadable frames.
* Print and save a structured preprocessing report.

### Step 3: Zero-Shot Anomaly Inference & Localization
* Run anomalous box extraction with existing precomputed features and real Detectron2 detections.
* Execute `getbox_ped2.py` to generate candidate anomalous box files.
* Execute `robust_filtering.py` with the CPU-compatible SAM 2 video predictor across all test segments.
* Save full segmentation results to `all_video_segments_10.pkl`.

### Step 4: Quantitative Ground-Truth Evaluation
* **Pixel-Level Evaluation:** Run `vsresults_process.py` and `pixle_level_evaluate.py` to compute pixel AUROC, Average Precision (AP), AUPRO, and F1 score against official ground truth masks.
* **Object-Level Evaluation:** Run `get_anomalies_path.py` and `compute_tbdc_rbdc.py` to evaluate Track-Based Detection Criterion (TBDC) and Region-Based Detection Criterion (RBDC).

### Step 5: Visual Result Generation (`outputs/ped2/`)
Create the 5 required subdirectories under `outputs/ped2/`:
1. `outputs/ped2/anomaly_scores/`: Frame-level anomaly score curves.
2. `outputs/ped2/bounding_boxes/`: Predicted anomalous bounding box coordinates and overlays.
3. `outputs/ped2/visualizations/`: Side-by-side comparison panels (Original, Predicted Box, Ground Truth, SAM 2 Mask).
4. `outputs/ped2/segmentation/`: Processed segmentation masks.
5. `outputs/ped2/evaluation/`: Metric summaries, ROC curves, and PR curves.

### Step 6: Unified Pipeline Entry Point (`run_ped2.py`)
Construct `run_ped2.py` supporting:
* `--check`: Verify environment, packages, and pretrained checkpoints.
* `--prepare`: Ingest dataset and generate metadata via `prepare_ped2.py`.
* `--inference`: Run feature scoring, box extraction, robust filtering, and SAM 2 tracking.
* `--evaluate`: Evaluate pixel-level and object-level metrics against ground truth.
* `--all`: Execute all stages sequentially end-to-end without retraining.

### Step 7: Final Documentation (`PED2_VALIDATION_REPORT.md`)
Deliver a comprehensive engineering report documenting:
* Exact commands, execution environment, and dataset metrics.
* Quantitative benchmark scores.
* Visual examples of correct detections and failure modes.
* Final validation status (**PASS / PARTIAL / FAIL**).
