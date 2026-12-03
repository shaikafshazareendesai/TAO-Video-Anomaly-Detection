"""
Script to unpack and format real UCSDped2 frames into TAO project directory structure.
Converts TIFF frames to JPEG and organizes ground-truth masks.
"""

import os
import glob
from PIL import Image
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
TARGET_DATA_DIR = os.path.join(BASE_DIR, "data", "ped2")

def find_ucsdped2_root():
    search_patterns = [
        os.path.join(DATASETS_DIR, "UCSD_Anomaly_Dataset.v1p2", "UCSDped2"),
        os.path.join(DATASETS_DIR, "UCSDped2"),
        os.path.join(DATASETS_DIR, "**", "UCSDped2"),
    ]
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        for m in matches:
            if os.path.isdir(m) and (os.path.exists(os.path.join(m, "Train")) or os.path.exists(os.path.join(m, "Test"))):
                return m
    return None

def convert_and_copy():
    ped2_root = find_ucsdped2_root()
    if not ped2_root:
        print(f"UCSDped2 folder not found under {DATASETS_DIR} yet.")
        return False

    print(f"Found UCSDped2 at: {ped2_root}")

    # 1. Process Train clips
    train_source = os.path.join(ped2_root, "Train")
    train_dest = os.path.join(TARGET_DATA_DIR, "training", "frames")
    os.makedirs(train_dest, exist_ok=True)

    if os.path.exists(train_source):
        train_folders = sorted([d for d in os.listdir(train_source) if os.path.isdir(os.path.join(train_source, d))])
        print(f"Processing {len(train_folders)} training clips...")
        for idx, folder in enumerate(tqdm(train_folders, desc="Train Clips")):
            clip_name = f"{idx + 1:02d}"
            out_clip_dir = os.path.join(train_dest, clip_name)
            os.makedirs(out_clip_dir, exist_ok=True)

            in_clip_dir = os.path.join(train_source, folder)
            files = sorted([f for f in os.listdir(in_clip_dir) if f.lower().endswith(('.tif', '.tiff', '.jpg', '.png'))])
            for f in files:
                in_path = os.path.join(in_clip_dir, f)
                frame_id = os.path.splitext(f)[0]
                # Keep numeric format e.g. 0001.jpg
                digits = ''.join(c for c in frame_id if c.isdigit())
                num = int(digits) if digits else 1
                out_path = os.path.join(out_clip_dir, f"{num:04d}.jpg")
                # Overwrite any previous dummy files with genuine frames
                with Image.open(in_path) as img:
                    img.convert("RGB").save(out_path, "JPEG")

    # 2. Process Test clips & Ground Truth Masks
    test_source = os.path.join(ped2_root, "Test")
    test_dest = os.path.join(TARGET_DATA_DIR, "testing", "frames")
    os.makedirs(test_dest, exist_ok=True)

    if os.path.exists(test_source):
        test_folders = sorted([d for d in os.listdir(test_source) if os.path.isdir(os.path.join(test_source, d)) and not d.endswith('_gt')])
        print(f"Processing {len(test_folders)} testing clips...")
        for idx, folder in enumerate(tqdm(test_folders, desc="Test Clips")):
            clip_name = f"{idx + 1:02d}"
            out_clip_dir = os.path.join(test_dest, clip_name)
            os.makedirs(out_clip_dir, exist_ok=True)

            in_clip_dir = os.path.join(test_source, folder)
            files = sorted([f for f in os.listdir(in_clip_dir) if f.lower().endswith(('.tif', '.tiff', '.jpg', '.png'))])
            for f in files:
                in_path = os.path.join(in_clip_dir, f)
                frame_id = os.path.splitext(f)[0]
                digits = ''.join(c for c in frame_id if c.isdigit())
                num = int(digits) if digits else 1
                out_path = os.path.join(out_clip_dir, f"{num:04d}.jpg")
                # Overwrite any previous dummy files with genuine frames
                with Image.open(in_path) as img:
                    img.convert("RGB").save(out_path, "JPEG")

            # Check for corresponding ground-truth mask folder
            gt_folder_name = f"{folder}_gt"
            in_gt_dir = os.path.join(test_source, gt_folder_name)
            if os.path.exists(in_gt_dir):
                out_gt_dir = os.path.join(test_dest, f"{clip_name}_gt")
                os.makedirs(out_gt_dir, exist_ok=True)
                gt_files = sorted([f for f in os.listdir(in_gt_dir) if f.lower().endswith(('.bmp', '.png', '.tif', '.jpg'))])
                for gf in gt_files:
                    in_gpath = os.path.join(in_gt_dir, gf)
                    frame_id = os.path.splitext(gf)[0]
                    digits = ''.join(c for c in frame_id if c.isdigit())
                    num = int(digits) if digits else 1
                    out_gpath = os.path.join(out_gt_dir, f"{num:04d}.bmp")
                    with Image.open(in_gpath) as img:
                        img.convert("L").save(out_gpath, "BMP")

    print("\n✅ Real UCSDped2 frames and ground-truth masks successfully formatted!")
    return True

if __name__ == "__main__":
    convert_and_copy()
