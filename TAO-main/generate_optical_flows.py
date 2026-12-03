"""
Generate dense optical flow fields for UCSDped2 training and testing splits.
Saves 2-channel (dx, dy) float32 numpy arrays matching the TAO format.
"""
import os
import cv2
import numpy as np
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PED2_DIR = os.path.join(BASE_DIR, "data", "ped2")

def process_split(split_name):
    frames_root = os.path.join(PED2_DIR, split_name, "frames")
    flows_root = os.path.join(PED2_DIR, split_name, "flows")
    os.makedirs(flows_root, exist_ok=True)

    if not os.path.exists(frames_root):
        print(f"Frames root {frames_root} not found!")
        return

    clip_dirs = sorted([d for d in os.listdir(frames_root) if os.path.isdir(os.path.join(frames_root, d)) and not d.endswith('_gt')])
    print(f"\nProcessing optical flows for {split_name} ({len(clip_dirs)} clips)...")

    for clip in tqdm(clip_dirs, desc=f"Flows ({split_name})"):
        in_dir = os.path.join(frames_root, clip)
        out_dir = os.path.join(flows_root, clip)
        os.makedirs(out_dir, exist_ok=True)

        frame_files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))])
        prev_gray = None

        for idx, f in enumerate(frame_files):
            img_path = os.path.join(in_dir, f)
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            out_name = os.path.splitext(f)[0] + ".npy"
            out_path = os.path.join(out_dir, out_name)

            if prev_gray is None or idx == 0:
                flow = np.zeros((h, w, 2), dtype=np.float32)
            else:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                ).astype(np.float32)

            np.save(out_path, flow)
            prev_gray = gray

if __name__ == "__main__":
    process_split("testing")
    process_split("training")
    print("\n✅ Dense optical flows generated successfully for all frames!")
