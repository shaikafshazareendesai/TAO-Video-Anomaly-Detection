import pickle
import numpy as np

import pickle
import numpy as np
import os
import argparse
import re

parser = argparse.ArgumentParser(description="Process video segmentation results")
parser.add_argument("--input", default="all_video_segments_10.pkl", help="Input pickle file path")
parser.add_argument("--output", default="processed_video_segments_sam_10.pkl", help="Output pickle file path")
args = parser.parse_args()

# 读取pkl文件
input_pickle_path = args.input
if not os.path.exists(input_pickle_path):
    for candidate in [os.path.join("../..", input_pickle_path), os.path.join("..", input_pickle_path)]:
        if os.path.exists(candidate):
            input_pickle_path = candidate
            break

with open(input_pickle_path, 'rb') as f:
    all_video_segments = pickle.load(f)

# 创建一个新的字典来存储处理后的数据
processed_video_segments = {}

# 遍历所有视频
for video_index, video_data in all_video_segments.items():
    # 提取数字索引
    digits = re.findall(r'\d+', str(video_index))
    new_video_index = int(digits[0]) if digits else int(video_index)
    processed_video_segments[new_video_index] = {}

    for frame_idx, frame_data in video_data.items():
        # 创建一个新的字典来存储二值化的分割结果
        binary_frame_data = {}

        # 遍历每个obj_id的分割结果
        for obj_id, mask in frame_data.items():
            # 将二值化结果存储到字典中
            binary_frame_data[obj_id] = mask

        # 将处理后的帧数据存储到新的字典中
        processed_video_segments[new_video_index][frame_idx] = binary_frame_data

# 保存处理后的数据到新的pkl文件
output_pickle_path = args.output
with open(output_pickle_path, 'wb') as f:
    pickle.dump(processed_video_segments, f)

print(f"Processing complete. Results are saved in '{output_pickle_path}'.")