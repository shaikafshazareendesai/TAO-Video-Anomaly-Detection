#!/usr/bin/env python3
"""
prepare_ped2.py
UCSD Ped2 Dataset Preprocessing and Formatting Pipeline for TAO (Track Any Anomalous Object, CVPR 2025).

Features:
- Automatically detects UCSD Ped2 raw directory or extracts from tar.gz
- Converts TIFF/image frames to standard RGB JPEG
- Preserves native dimensions (240x360), frame ordering, and aspect ratios
- Organizes folder structure:
    data/ped2/training/frames/{01..16}/*.jpg
    data/ped2/testing/frames/{01..12}/*.jpg
    data/ped2/testing/frames/{01..12}_gt/*.bmp
- Generates exact cumulative frame counts metadata:
    train_clip_lengths.npy (16 clips, 2550 frames)
    test_clip_lengths.npy (12 clips, 2010 frames)
- Validates all frames against corruption
- Produces a detailed Preprocessing Report JSON in outputs/ped2/
"""

import os
import sys
import glob
import tarfile
import json
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
TARGET_DIR = os.path.join(BASE_DIR, "data", "ped2")
OUTPUT_REPORT_DIR = os.path.join(BASE_DIR, "outputs", "ped2")

def find_or_extract_ucsdped2():
    """Finds existing UCSDped2 folder or extracts UCSD_Anomaly_Dataset.tar.gz."""
    candidate_paths = [
        os.path.join(BASE_DIR, "datasets", "UCSD_Anomaly_Dataset.v1p2", "UCSDped2"),
        os.path.join(WORKSPACE_ROOT, "datasets", "UCSD_Anomaly_Dataset.v1p2", "UCSDped2"),
        os.path.join(BASE_DIR, "datasets", "UCSDped2"),
        os.path.join(TARGET_DIR, "UCSDped2"),
    ]
    for p in candidate_paths:
        if os.path.exists(p) and os.path.exists(os.path.join(p, "Train")) and os.path.exists(os.path.join(p, "Test")):
            return p

    # Search for tar.gz archive
    archive_candidates = [
        os.path.join(WORKSPACE_ROOT, "UCSD_Anomaly_Dataset.tar.gz"),
        os.path.join(BASE_DIR, "UCSD_Anomaly_Dataset.tar.gz"),
        os.path.join(BASE_DIR, "datasets", "UCSD_Anomaly_Dataset.tar.gz"),
    ]
    tar_path = next((p for p in archive_candidates if os.path.exists(p)), None)
    if tar_path:
        dest_extract = os.path.join(BASE_DIR, "datasets")
        os.makedirs(dest_extract, exist_ok=True)
        print(f"📦 Extracting {tar_path} into {dest_extract}...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=dest_extract)
        for p in candidate_paths:
            if os.path.exists(p):
                return p

    return None

def process_and_validate_ped2(force_reprocess=False):
    ped2_raw = find_or_extract_ucsdped2()
    if not ped2_raw:
        print("❌ Error: Could not locate UCSDped2 dataset folder or archive.")
        return False, {}

    print(f"✅ Found raw UCSDped2 dataset at: {ped2_raw}")
    train_source = os.path.join(ped2_raw, "Train")
    test_source = os.path.join(ped2_raw, "Test")

    train_dest = os.path.join(TARGET_DIR, "training", "frames")
    test_dest = os.path.join(TARGET_DIR, "testing", "frames")
    os.makedirs(train_dest, exist_ok=True)
    os.makedirs(test_dest, exist_ok=True)
    os.makedirs(OUTPUT_REPORT_DIR, exist_ok=True)

    report = {
        "dataset": "UCSDped2",
        "raw_source": ped2_raw,
        "native_resolution": [240, 360],
        "format": "JPEG (RGB)",
        "train_clips": {},
        "test_clips": {},
        "total_train_frames": 0,
        "total_test_frames": 0,
        "errors": []
    }

    # 1. Process Training Clips (Train001 to Train016)
    train_folders = sorted([d for d in os.listdir(train_source) if os.path.isdir(os.path.join(train_source, d))])
    print(f"📂 Processing {len(train_folders)} training sequences...")

    train_cumulative_lengths = []
    train_total = 0

    for idx, folder_name in enumerate(tqdm(train_folders, desc="Processing Train Clips")):
        clip_num = f"{idx + 1:02d}"
        in_clip_dir = os.path.join(train_source, folder_name)
        out_clip_dir = os.path.join(train_dest, clip_num)
        os.makedirs(out_clip_dir, exist_ok=True)

        frame_files = sorted([
            f for f in os.listdir(in_clip_dir) 
            if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))
        ])

        clip_frame_count = 0
        for f in frame_files:
            in_file = os.path.join(in_clip_dir, f)
            digits = ''.join(c for c in os.path.splitext(f)[0] if c.isdigit())
            num = int(digits) if digits else (clip_frame_count + 1)
            out_file = os.path.join(out_clip_dir, f"{num:04d}.jpg")

            # Check if already processed and valid
            if not force_reprocess and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
                clip_frame_count += 1
                continue

            try:
                with Image.open(in_file) as img:
                    img_rgb = img.convert("RGB")
                    if img_rgb.size != (360, 240):
                        report["errors"].append(f"Unexpected size {img_rgb.size} in {in_file}")
                    img_rgb.save(out_file, "JPEG", quality=95)
                    clip_frame_count += 1
            except Exception as e:
                report["errors"].append(f"Error reading {in_file}: {str(e)}")

        train_total += clip_frame_count
        train_cumulative_lengths.append(train_total)
        report["train_clips"][clip_num] = {
            "source_folder": folder_name,
            "frame_count": clip_frame_count,
            "destination": out_clip_dir
        }

    report["total_train_frames"] = train_total

    # 2. Process Testing Clips (Test001 to Test012) & GT Masks
    test_folders = sorted([
        d for d in os.listdir(test_source) 
        if os.path.isdir(os.path.join(test_source, d)) and not d.endswith('_gt')
    ])
    print(f"📂 Processing {len(test_folders)} testing sequences and ground-truth masks...")

    test_cumulative_lengths = []
    test_total = 0

    for idx, folder_name in enumerate(tqdm(test_folders, desc="Processing Test Clips")):
        clip_num = f"{idx + 1:02d}"
        in_clip_dir = os.path.join(test_source, folder_name)
        out_clip_dir = os.path.join(test_dest, clip_num)
        os.makedirs(out_clip_dir, exist_ok=True)

        # Process Test Frames
        frame_files = sorted([
            f for f in os.listdir(in_clip_dir) 
            if f.lower().endswith(('.tif', '.tiff', '.jpg', '.jpeg', '.png'))
        ])

        clip_frame_count = 0
        for f in frame_files:
            in_file = os.path.join(in_clip_dir, f)
            digits = ''.join(c for c in os.path.splitext(f)[0] if c.isdigit())
            num = int(digits) if digits else (clip_frame_count + 1)
            out_file = os.path.join(out_clip_dir, f"{num:04d}.jpg")

            if not force_reprocess and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
                clip_frame_count += 1
                continue

            try:
                with Image.open(in_file) as img:
                    img_rgb = img.convert("RGB")
                    img_rgb.save(out_file, "JPEG", quality=95)
                    clip_frame_count += 1
            except Exception as e:
                report["errors"].append(f"Error reading {in_file}: {str(e)}")

        test_total += clip_frame_count
        test_cumulative_lengths.append(test_total)

        # Process Corresponding Ground-Truth Masks
        gt_source_dir = os.path.join(test_source, f"{folder_name}_gt")
        out_gt_dir = os.path.join(test_dest, f"{clip_num}_gt")
        gt_mask_count = 0

        if os.path.exists(gt_source_dir):
            os.makedirs(out_gt_dir, exist_ok=True)
            gt_files = sorted([
                f for f in os.listdir(gt_source_dir) 
                if f.lower().endswith(('.bmp', '.png', '.tif', '.jpg'))
            ])
            for gf in gt_files:
                in_gfile = os.path.join(gt_source_dir, gf)
                digits = ''.join(c for c in os.path.splitext(gf)[0] if c.isdigit())
                num = int(digits) if digits else (gt_mask_count + 1)
                out_gfile = os.path.join(out_gt_dir, f"{num:04d}.bmp")

                if not force_reprocess and os.path.exists(out_gfile) and os.path.getsize(out_gfile) > 0:
                    gt_mask_count += 1
                    continue

                try:
                    with Image.open(in_gfile) as gimg:
                        gimg.save(out_gfile, "BMP")
                        gt_mask_count += 1
                except Exception as e:
                    report["errors"].append(f"Error saving mask {in_gfile}: {str(e)}")

        report["test_clips"][clip_num] = {
            "source_folder": folder_name,
            "frame_count": clip_frame_count,
            "gt_mask_count": gt_mask_count,
            "destination": out_clip_dir
        }

    report["total_test_frames"] = test_total

    # 3. Save Metadata Arrays
    train_clip_npy = os.path.join(TARGET_DIR, "train_clip_lengths.npy")
    test_clip_npy = os.path.join(TARGET_DIR, "test_clip_lengths.npy")

    np.save(train_clip_npy, np.array(train_cumulative_lengths, dtype=np.int32))
    np.save(test_clip_npy, np.array(test_cumulative_lengths, dtype=np.int32))

    print(f"📊 Saved train_clip_lengths.npy: {train_cumulative_lengths}")
    print(f"📊 Saved test_clip_lengths.npy: {test_cumulative_lengths}")

    # 4. Save and Print Preprocessing Report
    report_path = os.path.join(OUTPUT_REPORT_DIR, "preprocessing_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ PREPROCESSING REPORT ================")
    print(f"• Dataset: {report['dataset']}")
    print(f"• Training Sequences: {len(report['train_clips'])} clips ({report['total_train_frames']} frames)")
    print(f"• Testing Sequences: {len(report['test_clips'])} clips ({report['total_test_frames']} frames)")
    print(f"• Native Resolution: {report['native_resolution'][1]}x{report['native_resolution'][0]} (WxH)")
    print(f"• Preprocessing Errors: {len(report['errors'])}")
    print(f"• Report File Saved: {report_path}")
    print("======================================================\n")

    return True, report

if __name__ == "__main__":
    process_and_validate_ped2()
