import pickle
import os
import cv2
import numpy as np
# 指定 all_video_segments.pkl 文件路径
candidates = ["all_video_segments_10.pkl", "../../all_video_segments_10.pkl", "../all_video_segments_10.pkl"]
input_pickle_path = next((p for p in candidates if os.path.exists(p)), "all_video_segments_10.pkl")

# 从文件加载 all_video_segments 字典
with open(input_pickle_path, 'rb') as f:
    all_video_segments = pickle.load(f)

# 指定保存的输出目录
output_dir = "video_segments_boxes_sam_10"
os.makedirs(output_dir, exist_ok=True)

# 遍历每个视频和相应的分割结果
for video_name, video_data in all_video_segments.items():
    # 收集边界框文本
    lines = []
    for frame_idx, objects in video_data.items():
        for obj_id, mask in objects.items():
            mask_uint8 = (mask[0] > 0).astype(np.uint8) if mask.ndim == 3 else (mask > 0).astype(np.uint8)
            non_zero_y, non_zero_x = np.where(mask_uint8 > 0)
            if non_zero_x.size > 0 and non_zero_y.size > 0:
                x_min, x_max = non_zero_x.min(), non_zero_x.max()
                y_min, y_max = non_zero_y.min(), non_zero_y.max()
                lines.append(f"{frame_idx+1},{x_min},{y_min},{x_max},{y_max},1\n")

    # 同时保存为 01.txt 与 video_01.txt，以兼容不同的 GT track 命名
    v_clean = video_name.replace("video_", "")
    out_files = [f"{v_clean}.txt", f"video_{v_clean}.txt"]
    for out_name in out_files:
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, 'w') as f:
            f.writelines(lines)
        print(f"Processed and saved segmentation results for {video_name} to {out_path}")
