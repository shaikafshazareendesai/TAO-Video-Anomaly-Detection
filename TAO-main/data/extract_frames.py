# import cv2
# import numpy as np
# import os
# from pathlib import *

# path_videos = "shanghaitech/training/videos/"
# path_frames = "shanghaitech/training/frames/"


# films = list()
# files = (x for x in Path(path_videos).iterdir() if x.is_file())
# for file in files:
#     print(str(file.name).split(".")[0], "is a file!")
#     films.append(file)

# for i, film in enumerate(films):
#     count = 0
#     vidcap = cv2.VideoCapture(str(film))
#     success, image = vidcap.read()
#     mapp = str(film.name).split(".")[0]
#     while success:
#         name = "shanghaitech/training/frames/%s/%d.jpg" % (mapp, count)
#         if not os.path.isdir("shanghaitech/training/frames/%s" % mapp):
#             os.mkdir("shanghaitech/training/frames/%s" % mapp)
#         cv2.imwrite(name, image)     # save frame as JPEG file
#         success, image = vidcap.read()
#         count += 1


import cv2
import os
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Extract video frames into image sequences")
parser.add_argument("--dataset_name", type=str, default="ped2", help="Dataset name (e.g. ped2, avenue, shanghaitech)")
parser.add_argument("--split", type=str, default="testing", choices=["training", "testing"], help="Dataset split")
parser.add_argument("--videos_dir", type=str, default=None, help="Custom directory containing videos")
parser.add_argument("--frames_dir", type=str, default=None, help="Custom directory to save extracted frames")
args = parser.parse_args()

base_dir = os.path.dirname(os.path.abspath(__file__))
path_videos = args.videos_dir or os.path.join(base_dir, args.dataset_name, f"{args.split}_videos")
path_frames = args.frames_dir or os.path.join(base_dir, args.dataset_name, args.split, "frames")

os.makedirs(path_frames, exist_ok=True)
print(f"Reading videos from: {path_videos}")
print(f"Extracting frames to: {path_frames}")

video_extensions = {".avi", ".mp4", ".mov", ".mkv"}
video_files = []
if os.path.exists(path_videos):
    video_files = [f for f in Path(path_videos).iterdir() if f.is_file() and f.suffix.lower() in video_extensions]

if not video_files:
    print(f"No video files found in {path_videos}. Place video files (.avi, .mp4) to extract.")
else:
    for vid_file in sorted(video_files):
        mapp = vid_file.stem
        out_sub_dir = os.path.join(path_frames, mapp)
        os.makedirs(out_sub_dir, exist_ok=True)

        vidcap = cv2.VideoCapture(str(vid_file))
        success, image = vidcap.read()
        count = 0
        while success:
            frame_path = os.path.join(out_sub_dir, f"{count:04d}.jpg")
            cv2.imwrite(frame_path, image)
            success, image = vidcap.read()
            count += 1
        print(f"Extracted {count} frames from {vid_file.name} -> {out_sub_dir}")