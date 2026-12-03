import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

class UCSDPed2Dataset(Dataset):
    """
    Dataset loader for UCSDped2 pixel-level evaluation.
    Compatible with TAO benchmark evaluation scripts.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        if not os.path.exists(root_dir):
            print(f"Warning: root_dir {root_dir} does not exist. Dataset initialized with 0 samples.")
            return

        # Find video directories
        subdirs = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d)) and not d.endswith('_gt')
        ])

        for video_idx, video_name in enumerate(subdirs):
            video_path = os.path.join(root_dir, video_name)
            gt_path = os.path.join(root_dir, f"{video_name}_gt")
            
            frame_files = sorted([
                f for f in os.listdir(video_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.bmp'))
            ])

            for frame_idx, frame_file in enumerate(frame_files):
                frame_img_path = os.path.join(video_path, frame_file)
                
                # Check for corresponding ground-truth mask
                mask_file_name = os.path.splitext(frame_file)[0] + ".bmp"
                mask_img_path = os.path.join(gt_path, mask_file_name)
                if not os.path.exists(mask_img_path):
                    # Try matching same extension or .png
                    mask_img_path = os.path.join(gt_path, frame_file)
                
                self.samples.append({
                    'image_path': frame_img_path,
                    'mask_path': mask_img_path if os.path.exists(mask_img_path) else None,
                    'video_index': video_idx,
                    'frame_index': frame_idx,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        
        # Load image
        img = Image.open(item['image_path']).convert('RGB')
        w, h = img.size
        
        # Load or generate ground truth mask
        if item['mask_path'] is not None and os.path.exists(item['mask_path']):
            mask_img = Image.open(item['mask_path']).convert('L')
            mask = np.array(mask_img, dtype=np.float32)
            mask = (mask > 128).astype(np.float32)
        else:
            mask = np.zeros((h, w), dtype=np.float32)
            
        anomaly = 1 if mask.sum() > 0 else 0
        
        if self.transform:
            img = self.transform(img)
            
        return {
            'image': img,
            'mask': mask,
            'anomaly': anomaly,
            'anomaly_box': [],
            'video_index': item['video_index'],
            'frame_index': item['frame_index']
        }
