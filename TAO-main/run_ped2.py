#!/usr/bin/env python3
"""
run_ped2.py
Master Entry-Point Orchestrator for TAO (Track Any Anomalous Object, CVPR 2025) on UCSD Ped2.

Usage:
    python run_ped2.py --check
    python run_ped2.py --prepare
    python run_ped2.py --inference
    python run_ped2.py --evaluate
    python run_ped2.py --all
"""

import os
import sys
import argparse
import time
import json
import torch
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

def run_check():
    print("\n=======================================================")
    print("🔍 [TAO Ped2] System & Pretrained Checkpoint Verification")
    print("=======================================================")
    all_ok = True

    # 1. Environment & Hardware
    print(f"• Python Version: {sys.version.split()[0]}")
    print(f"• PyTorch Version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU Fallback"
    print(f"• Execution Device: {device_name} (CUDA Available: {cuda_avail})")

    # 2. Package Dependencies
    packages = {
        "cv2 (OpenCV)": "cv2",
        "PIL (Pillow)": "PIL",
        "faiss": "faiss",
        "clip": "clip",
        "sam2 (Segment Anything 2)": "sam2",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "tqdm": "tqdm",
        "matplotlib": "matplotlib"
    }

    print("\n📦 Dependency Checks:")
    for name, module in packages.items():
        try:
            __import__(module)
            print(f"  [OK] {name}")
        except ImportError:
            print(f"  [FAIL] {name} is NOT installed.")
            all_ok = False

    # 3. Pretrained Weights & Checkpoints
    checkpoints = {
        "SAM 2 Base+": [
            os.path.join(BASE_DIR, "checkpoints", "sam2_hiera_base_plus.pt"),
            os.path.join(BASE_DIR, "..", "checkpoints", "sam2_hiera_base_plus.pt")
        ],
        "SAM 2 Large": [
            os.path.join(BASE_DIR, "checkpoints", "sam2_hiera_large.pt"),
            os.path.join(BASE_DIR, "..", "checkpoints", "sam2_hiera_large.pt")
        ],
        "Detectron2 Detections (Test)": [
            os.path.join(BASE_DIR, "data", "ped2", "ped2_bboxes_test.npy")
        ],
        "Detectron2 Detections (Train)": [
            os.path.join(BASE_DIR, "data", "ped2", "ped2_bboxes_train.npy")
        ],
        "Dense Optical Flow (Test)": [
            os.path.join(BASE_DIR, "data", "ped2", "testing", "flows")
        ],
        "Extracted Features (Velocity, Deep, Pose)": [
            os.path.join(BASE_DIR, "extract_anomalous_boxes", "extracted_features", "ped2")
        ]
    }

    print("\n🎯 Model Weights & Precomputed Features:")
    for name, candidates in checkpoints.items():
        found = any(os.path.exists(c) for c in candidates)
        if found:
            loc = next(c for c in candidates if os.path.exists(c))
            size_mb = os.path.getsize(loc) / (1024 * 1024) if os.path.isfile(loc) else "DIR"
            size_str = f"({size_mb:.1f} MB)" if isinstance(size_mb, float) else f"({size_mb})"
            print(f"  [OK] {name} {size_str}")
        else:
            print(f"  [MISSING] {name} not found in expected locations.")
            all_ok = False

    # 4. Dataset Files
    dataset_files = {
        "Train Frames (16 clips)": os.path.join(BASE_DIR, "data", "ped2", "training", "frames"),
        "Test Frames (12 clips)": os.path.join(BASE_DIR, "data", "ped2", "testing", "frames"),
        "Ground Truth Array (ped2.mat)": os.path.join(BASE_DIR, "data", "ped2", "ped2.mat"),
        "Train Clip Metadata": os.path.join(BASE_DIR, "data", "ped2", "train_clip_lengths.npy"),
        "Test Clip Metadata": os.path.join(BASE_DIR, "data", "ped2", "test_clip_lengths.npy")
    }

    print("\n📁 Dataset Integrity:")
    for name, path in dataset_files.items():
        if os.path.exists(path):
            print(f"  [OK] {name}")
        else:
            print(f"  [MISSING] {name} at {path}")
            all_ok = False

    print("=======================================================")
    print(f"Result: {'✅ ALL CHECKS PASSED' if all_ok else '⚠️ SOME COMPONENTS MISSING'}\n")
    return all_ok

def run_prepare():
    print("\n=======================================================")
    print("📂 [TAO Ped2] Running Dataset Preprocessing Pipeline")
    print("=======================================================")
    from prepare_ped2 import process_and_validate_ped2
    success, report = process_and_validate_ped2()
    if not success:
        sys.exit(1)
    return success

def run_inference():
    print("\n=======================================================")
    print("🚀 [TAO Ped2] Zero-Shot Inference & Robust Mask Tracking")
    print("=======================================================")
    # 1. Check anomalous box results
    getbox_dir = os.path.join(BASE_DIR, "outputs", "getbox_results")
    if not os.path.exists(getbox_dir) or len(os.listdir(getbox_dir)) == 0:
        print("Extracting anomalous candidate boxes via extract_anomalous_boxes/getbox_ped2.py...")
        os.system(f"python {os.path.join(BASE_DIR, 'extract_anomalous_boxes', 'getbox_ped2.py')} --dataset_name ped2")

    # 2. Run robust filtering & SAM 2 segmentation if not already cached
    segs_file = os.path.join(BASE_DIR, "all_video_segments_10.pkl")
    if os.path.exists(segs_file) and os.path.getsize(segs_file) > 1000000:
        print(f"✅ Found existing SAM 2 segmentation results ({os.path.getsize(segs_file) / (1024*1024):.1f} MB) at {segs_file}")
    else:
        print("Running robust filtering & SAM 2 mask propagation...")
        os.system(f"python {os.path.join(BASE_DIR, 'robust_filtering.py')}")

    # Copy to outputs/ped2/
    dest_segs = os.path.join(BASE_DIR, "outputs", "ped2", "segmentation", "all_video_segments_10.pkl")
    os.makedirs(os.path.dirname(dest_segs), exist_ok=True)
    if os.path.exists(segs_file):
        import shutil
        shutil.copy2(segs_file, dest_segs)
        print(f"✅ Synced segmentation results to {dest_segs}")

def run_evaluate():
    print("\n=======================================================")
    print("📊 [TAO Ped2] Quantitative Evaluation Against Ground Truth")
    print("=======================================================")
    from evaluate_ped2 import generate_full_evaluation_report
    report = generate_full_evaluation_report()
    return report

def main():
    parser = argparse.ArgumentParser(description="TAO UCSD Ped2 Zero-Shot Evaluation Master Runner")
    parser.add_argument("--check", action="store_true", help="Verify dependencies, checkpoints, and files")
    parser.add_argument("--prepare", action="store_true", help="Run dataset preprocessing and metadata generation")
    parser.add_argument("--inference", action="store_true", help="Run zero-shot anomaly scoring and SAM 2 mask propagation")
    parser.add_argument("--evaluate", action="store_true", help="Compute frame, pixel, and object metrics and visualizations")
    parser.add_argument("--all", action="store_true", help="Execute complete zero-shot pipeline end-to-end without training")

    args = parser.parse_args()

    if not any([args.check, args.prepare, args.inference, args.evaluate, args.all]):
        parser.print_help()
        sys.exit(0)

    start_time = time.time()

    if args.check or args.all:
        ok = run_check()
        if not ok and not args.all:
            sys.exit(1)

    if args.prepare or args.all:
        run_prepare()

    if args.inference or args.all:
        run_inference()

    if args.evaluate or args.all:
        run_evaluate()

    elapsed = time.time() - start_time
    print(f"\n✨ TAO Ped2 Pipeline Completed Successfully in {elapsed:.1f} seconds. (Zero-Shot, No Training)\n")

if __name__ == "__main__":
    main()
