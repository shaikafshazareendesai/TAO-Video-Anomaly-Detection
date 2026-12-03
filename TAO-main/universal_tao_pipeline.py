import os
import sys
import glob
import json
import time
import pickle
import shutil
import logging
import cv2
import numpy as np
import torch
from scipy.spatial.distance import euclidean

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(1e-6, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1e-6, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def check_proximity(boxA, boxB, distance_threshold=35, iou_threshold=0.25):
    center_xA = (boxA[0] + boxA[2]) / 2.0
    center_yA = (boxA[1] + boxA[3]) / 2.0
    center_xB = (boxB[0] + boxB[2]) / 2.0
    center_yB = (boxB[1] + boxB[3]) / 2.0
    dist = euclidean((center_xA, center_yA), (center_xB, center_yB))
    iou = calculate_iou(boxA, boxB)
    return dist <= distance_threshold or iou >= iou_threshold

class UniversalTAOPipeline:
    """
    Universal Track Any Anomalous Object (TAO) Pipeline:
    Ingests ANY video (.mp4/.avi/frames), automatically extracts frames,
    detects anomalies dynamically via motion/optical flow, applies robust temporal filtering,
    and uses SAM 2 to track and segment anomalous objects end-to-end.
    """
    def __init__(self, checkpoint_path=None, config_path=None, device=None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Candidate checkpoints
        default_ckpts = [
            os.path.join(base_dir, "checkpoints", "sam2_hiera_base_plus.pt"),
            os.path.join(base_dir, "..", "checkpoints", "sam2_hiera_base_plus.pt"),
            os.path.join(base_dir, "checkpoints", "sam2_hiera_large.pt"),
            os.path.join(base_dir, "..", "checkpoints", "sam2_hiera_large.pt")
        ]
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.checkpoint_path = checkpoint_path
        else:
            self.checkpoint_path = next((p for p in default_ckpts if os.path.exists(p)), None)
            
        self.config_path = config_path or "configs/sam2/sam2_hiera_b+.yaml"
        self._predictor = None
        logging.info(f"Initialized UniversalTAOPipeline (Device: {self.device}, Checkpoint: {self.checkpoint_path})")

    @property
    def predictor(self):
        if self._predictor is None:
            if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"SAM 2 checkpoint not found at: {self.checkpoint_path}")
            from sam2.build_sam import build_sam2_video_predictor
            logging.info(f"Loading SAM 2 Video Predictor ({self.config_path}) onto {self.device}...")
            self._predictor = build_sam2_video_predictor(self.config_path, self.checkpoint_path, device=self.device)
            logging.info("SAM 2 Video Predictor successfully loaded.")
        return self._predictor

    def extract_frames(self, input_path, output_dir, max_frames=None, target_fps=None):
        """
        Extracts frames from a video file or copies/verifies an existing frames directory.
        Strictly respects max_frames and target_fps for both file and directory inputs.
        """
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        if os.path.isdir(input_path):
            frame_files = sorted([
                f for f in os.listdir(input_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            if not frame_files:
                raise ValueError(f"No image frames found in directory: {input_path}")

            orig_fps = 20.0
            step = 1
            if target_fps and orig_fps > target_fps:
                step = max(1, int(round(orig_fps / target_fps)))

            saved_idx = 0
            for idx, fname in enumerate(frame_files):
                if idx % step == 0:
                    src = os.path.join(input_path, fname)
                    dst = os.path.join(output_dir, f"{saved_idx:05d}.jpg")
                    shutil.copy2(src, dst)
                    saved_idx += 1
                    if max_frames and saved_idx >= max_frames:
                        break

            eff_fps = orig_fps / step
            logging.info(f"Directory input: Extracted {saved_idx} frames to {output_dir} at {eff_fps:.1f} FPS (subsample step={step})")
            return output_dir, saved_idx, eff_fps

        elif os.path.isfile(input_path):
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise IOError(f"Cannot open video file: {input_path}")

            orig_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logging.info(f"Extracting video '{os.path.basename(input_path)}': {frame_count} frames @ {orig_fps:.1f} FPS")

            frame_idx = 0
            saved_idx = 0
            step = 1
            if target_fps and orig_fps > target_fps:
                step = max(1, int(round(orig_fps / target_fps)))

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    out_path = os.path.join(output_dir, f"{saved_idx:05d}.jpg")
                    cv2.imwrite(out_path, frame)
                    saved_idx += 1
                    if max_frames and saved_idx >= max_frames:
                        break
                frame_idx += 1

            cap.release()
            eff_fps = orig_fps / step
            logging.info(f"Successfully extracted {saved_idx} frames to {output_dir} at {eff_fps:.1f} FPS")
            return output_dir, saved_idx, eff_fps
        else:
            raise FileNotFoundError(f"Input path does not exist: {input_path}")

    def detect_anomalies_and_candidates(self, frames_dir, sensitivity=1.0, min_blob_area=100):
        """
        Dynamically analyzes motion and appearance across frames using Dense Optical Flow.
        Estimates the baseline normal motion distribution and detects anomalous outliers.
        Returns:
            has_anomaly: bool
            anomalous_boxes: {frame_idx: [[x1, y1, x2, y2, score], ...]}
            stats: dict of baseline metrics
        """
        frame_files = sorted([
            f for f in os.listdir(frames_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        num_frames = len(frame_files)
        if num_frames < 2:
            return False, {}, {}

        logging.info(f"Analyzing {num_frames} frames for motion & anomalies (Sensitivity: {sensitivity})...")
        
        all_detections = {}
        all_speeds = []
        
        # Pass 1: Compute Dense Optical Flow and candidate moving objects
        prev_gray = None
        for idx in range(num_frames):
            frame_path = os.path.join(frames_dir, frame_files[idx])
            img = cv2.imread(frame_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            
            if prev_gray is None:
                prev_gray = gray
                all_detections[idx] = []
                continue

            # Dense Farneback Optical Flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

            # Foreground motion mask (adaptive threshold)
            motion_thresh = max(0.8, np.median(mag) + 1.2 * np.std(mag))
            motion_mask = (mag > motion_thresh).astype(np.uint8) * 255
            
            # Morphological cleanup
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
            motion_mask = cv2.dilate(motion_mask, kernel, iterations=2)

            contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            frame_boxes = []
            h_img, w_img = gray.shape
            max_blob_area = 0.5 * (h_img * w_img)
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if min_blob_area <= area <= max_blob_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    # Compute mean speed inside the bounding box
                    box_mag = mag[y:y+h, x:x+w]
                    mean_speed = float(np.mean(box_mag)) if box_mag.size > 0 else 0.0
                    frame_boxes.append({
                        "bbox": [x, y, x + w, y + h],
                        "speed": mean_speed,
                        "area": area,
                        "aspect_ratio": float(w) / max(1.0, float(h))
                    })
                    all_speeds.append(mean_speed)

            all_detections[idx] = frame_boxes
            prev_gray = gray

        if not all_speeds:
            logging.info("No moving objects detected in sequence.")
            return False, {}, {"mean_speed": 0, "max_speed": 0}

        # Pass 2: Statistical Baseline & Anomaly Thresholding
        all_speeds = np.array(all_speeds)
        median_speed = float(np.median(all_speeds))
        std_speed = float(np.std(all_speeds)) if np.std(all_speeds) > 0 else 1.0
        p90_speed = float(np.percentile(all_speeds, 90))
        max_speed = float(np.max(all_speeds))

        # Speed ratio over median and z-score
        # High speed (bicycles, vehicles, runners, skateboards) vs normal walking speed
        min_speed_floor = 0.60 / max(0.2, sensitivity)
        speed_threshold = max(min_speed_floor, median_speed + (1.8 / max(0.1, sensitivity)) * std_speed)
        
        logging.info(f"Speed Baseline -> Median: {median_speed:.2f}, Std: {std_speed:.2f}, 90th%: {p90_speed:.2f}, Max: {max_speed:.2f}, AnomThreshold: {speed_threshold:.2f} (Floor: {min_speed_floor:.2f})")

        anomalous_boxes = {}
        total_anom_boxes = 0

        for idx, boxes in all_detections.items():
            anom_in_frame = []
            for b in boxes:
                speed = b["speed"]
                bbox = b["bbox"]
                area = b["area"]
                
                speed_ratio = speed / max(0.08, median_speed)
                speed_z = (speed - median_speed) / max(0.05, std_speed)
                
                # Anomaly criteria: object is statistically faster than normal flow (e.g. bicycle/cart/skater)
                is_speed_outlier = (speed >= min_speed_floor) and (speed_ratio >= (1.30 / max(0.2, sensitivity))) and (speed_z >= (1.8 / max(0.2, sensitivity)))
                raw_score = speed_z * 20.0 * sensitivity
                
                if (speed >= speed_threshold and speed_ratio >= 1.25) or is_speed_outlier:
                    anom_in_frame.append((bbox, float(max(10.0, raw_score))))
                    total_anom_boxes += 1
            
            if anom_in_frame:
                anomalous_boxes[idx] = anom_in_frame

        has_anomaly = (total_anom_boxes >= 3)  # Require persistent anomaly across frames
        stats = {
            "median_speed": median_speed,
            "std_speed": std_speed,
            "speed_threshold": speed_threshold,
            "max_speed": max_speed,
            "total_anom_boxes": total_anom_boxes,
            "has_anomaly": has_anomaly
        }
        
        logging.info(f"Anomaly Detection Result: has_anomaly={has_anomaly} (Flagged {total_anom_boxes} anomalous boxes)")
        return has_anomaly, anomalous_boxes, stats

    def robust_temporal_filter(self, anomalous_boxes, num_frames, min_consecutive=3, distance_threshold=35, iou_threshold=0.25):
        """
        Filters anomalous candidate boxes using temporal consistency and tracks object IDs.
        Filters out single-frame false alarms and noise.
        """
        if not anomalous_boxes:
            return {}

        frame_boxes = {}
        box_id_tracker = {}
        global_obj_id = 0
        unassigned_obj_ids = []

        first_frame_idx = next((idx for idx, boxes in anomalous_boxes.items() if boxes), None)
        if first_frame_idx is None:
            return {}

        # First frame candidate assignment
        for boxA, score in anomalous_boxes[first_frame_idx]:
            is_valid_target = False
            for next_frame in range(first_frame_idx + 1, min(first_frame_idx + 6, num_frames)):
                if next_frame in anomalous_boxes:
                    for next_box, _ in anomalous_boxes[next_frame]:
                        if check_proximity(boxA, next_box, distance_threshold, iou_threshold):
                            is_valid_target = True
                            break
                if is_valid_target:
                    break

            if is_valid_target:
                boxA_key = tuple(boxA)
                box_id_tracker[boxA_key] = global_obj_id
                global_obj_id += 1

        # Subsequent frames tracking & association
        for frame_idx in sorted(anomalous_boxes.keys()):
            box_list = anomalous_boxes[frame_idx]
            used_obj_ids = set()

            # Inherit object IDs from recent frames
            for boxA, score in box_list:
                boxA_key = tuple(boxA)
                inherited_id = None
                for prev_frame in range(max(0, frame_idx - 5), frame_idx):
                    if prev_frame in anomalous_boxes:
                        for prev_box, _ in anomalous_boxes[prev_frame]:
                            prev_key = tuple(prev_box)
                            p_id = box_id_tracker.get(prev_key)
                            if p_id is not None and p_id not in used_obj_ids:
                                if check_proximity(boxA, prev_box, distance_threshold, iou_threshold):
                                    inherited_id = p_id
                                    break
                    if inherited_id is not None:
                        break

                if inherited_id is not None:
                    box_id_tracker[boxA_key] = inherited_id
                    used_obj_ids.add(inherited_id)

            # Discover new persistent targets (persisting >= min_consecutive frames)
            for boxA, score in box_list:
                boxA_key = tuple(boxA)
                if box_id_tracker.get(boxA_key) is None:
                    consec_count = 0
                    for next_frame in range(frame_idx + 1, min(frame_idx + 6, num_frames)):
                        if next_frame in anomalous_boxes:
                            for next_box, _ in anomalous_boxes[next_frame]:
                                if check_proximity(boxA, next_box, distance_threshold, iou_threshold):
                                    consec_count += 1
                                    break
                    if consec_count >= (min_consecutive - 1):
                        box_id_tracker[boxA_key] = global_obj_id
                        global_obj_id += 1

        # Build output filtered boxes with obj_id
        filtered_results = {}
        for frame_idx, box_list in anomalous_boxes.items():
            tracked_boxes = []
            for boxA, score in box_list:
                boxA_key = tuple(boxA)
                obj_id = box_id_tracker.get(boxA_key)
                if obj_id is not None:
                    tracked_boxes.append((boxA, score, obj_id))
            if tracked_boxes:
                filtered_results[frame_idx] = tracked_boxes

        logging.info(f"Robust Filtering: Retained {len(filtered_results)} frames with {global_obj_id} persistent tracked object(s).")
        return filtered_results

    def run_sam2_tracking(self, frames_dir, filtered_boxes, progress_callback=None, max_sam_objects=2):
        """
        Runs SAM 2 Video Predictor with filtered anomalous object prompts.
        Optimized for CPU: tracks top persistent objects across the active anomaly window.
        """
        if not filtered_boxes:
            logging.info("No filtered boxes for SAM 2 tracking.")
            return {}

        inference_state = self.predictor.init_state(video_path=frames_dir)
        self.predictor.reset_state(inference_state)

        # 1. Identify top persistent objects to track
        obj_stats = {}
        for f_idx, box_list in filtered_boxes.items():
            for boxA, score, obj_id in box_list:
                if obj_id not in obj_stats:
                    obj_stats[obj_id] = {
                        "count": 0,
                        "max_score": 0.0,
                        "earliest_frame": f_idx,
                        "first_box": boxA
                    }
                obj_stats[obj_id]["count"] += 1
                obj_stats[obj_id]["max_score"] = max(obj_stats[obj_id]["max_score"], score)

        # Select top objects by persistence count * max score
        top_obj_ids = set(sorted(
            obj_stats.keys(),
            key=lambda o: obj_stats[o]["count"] * obj_stats[o]["max_score"],
            reverse=True
        )[:max_sam_objects])

        # 2. Register prompt ONCE per top object on its earliest frame (no duplicates)
        for obj_id in sorted(top_obj_ids):
            info = obj_stats[obj_id]
            earliest_frame = info["earliest_frame"]
            boxA = info["first_box"]
            cx = int((boxA[0] + boxA[2]) / 2.0)
            cy = int((boxA[1] + boxA[3]) / 2.0)
            points = np.array([(cx, cy)], dtype=np.float32)
            labels = np.ones(1, dtype=np.int32)
            box_np = np.array(boxA, dtype=np.float32)

            self.predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=earliest_frame,
                obj_id=obj_id,
                points=points,
                labels=labels,
                box=box_np
            )

        logging.info(f"SAM 2: Registered prompts for {len(top_obj_ids)} key object(s) {top_obj_ids}. Starting propagation...")

        # 3. Determine active temporal window for fast propagation
        all_anom_frames = sorted(filtered_boxes.keys())
        min_anom_frame = min(all_anom_frames)
        max_anom_frame = max(all_anom_frames)
        total_frames = inference_state["num_frames"]

        start_f = max(0, min_anom_frame - 3)
        track_len = min(total_frames - start_f, (max_anom_frame - start_f) + 10)

        video_segments = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
            inference_state, start_frame_idx=start_f, max_frame_num_to_track=track_len
        ):
            video_segments[out_frame_idx] = {
                out_obj_id: (out_mask_logits[i].cpu().numpy() > 0.0)
                for i, out_obj_id in enumerate(out_obj_ids)
            }
            if progress_callback:
                progress_callback(out_frame_idx - start_f, track_len)

        logging.info(f"SAM 2 propagation complete: {len(video_segments)} frames segmented across active window [{start_f}..{start_f+track_len}].")
        return video_segments

    def render_annotated_video(self, frames_dir, video_segments, filtered_boxes, output_video_path, fps=20.0):
        """
        Blends SAM 2 masks with glowing transparent colors, draws bounding boxes,
        and compiles the full annotated video.
        """
        frame_files = sorted([
            f for f in os.listdir(frames_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        if not frame_files:
            return None

        first_img = cv2.imread(os.path.join(frames_dir, frame_files[0]))
        h, w, _ = first_img.shape

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

        colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 128, 0),  # Orange
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (255, 200, 0),  # Cyan
        ]

        for idx, fname in enumerate(frame_files):
            frame = cv2.imread(os.path.join(frames_dir, fname))
            if frame is None:
                continue

            vis_frame = frame.copy()
            overlay = frame.copy()

            # 1. Overlay SAM 2 Segmentation Masks
            frame_masks = video_segments.get(idx, {})
            has_mask = False
            for obj_id, mask in frame_masks.items():
                if mask.ndim == 3:
                    binary_mask = mask[0]
                else:
                    binary_mask = mask
                if binary_mask.shape != (h, w):
                    binary_mask = cv2.resize(binary_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

                if np.any(binary_mask):
                    has_mask = True
                    color = colors[int(obj_id) % len(colors)]
                    overlay[binary_mask] = color
                    # Draw contour boundary
                    contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_frame, contours, -1, color, 2)

            if has_mask:
                vis_frame = cv2.addWeighted(overlay, 0.45, vis_frame, 0.55, 0)

            # 2. Draw Bounding Boxes and Labels
            if idx in filtered_boxes:
                for boxA, score, obj_id in filtered_boxes[idx]:
                    x1, y1, x2, y2 = [int(v) for v in boxA]
                    color = colors[int(obj_id) % len(colors)]
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ANOMALY #{obj_id} (Score:{score:.1f})"
                    cv2.putText(vis_frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.circle(vis_frame, (int((x1+x2)/2), int((y1+y2)/2)), 4, color, -1)

            # Status Banner
            status_text = "STATUS: ANOMALY DETECTED" if (has_mask or idx in filtered_boxes) else "STATUS: NORMAL"
            banner_color = (0, 0, 220) if (has_mask or idx in filtered_boxes) else (0, 180, 0)
            cv2.rectangle(vis_frame, (10, 10), (260, 36), (20, 20, 20), -1)
            cv2.putText(vis_frame, status_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, banner_color, 1, cv2.LINE_AA)

            out.write(vis_frame)

        out.release()
        logging.info(f"Rendered annotated video saved to: {output_video_path}")
        return output_video_path

    def process_video(self, input_path, run_dir=None, sensitivity=1.0, max_frames=None, target_fps=None, progress_callback=None):
        """
        Executes the full pipeline on ANY input video:
        1. Extract frames
        2. Detect moving objects & score anomalies
        3. Apply robust temporal filtering
        4. Run SAM 2 tracking & segmentation
        5. Render output video & serialize metadata
        """
        start_time = time.time()
        video_name = os.path.splitext(os.path.basename(input_path.rstrip("/\\")))[0]
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
        if not run_dir:
            run_dir = os.path.join(base_dir, "outputs", "runs", video_name)
        
        frames_dir = os.path.join(run_dir, "frames")
        os.makedirs(run_dir, exist_ok=True)

        # Step 1: Extract frames
        frames_dir, num_frames, fps = self.extract_frames(input_path, frames_dir, max_frames=max_frames, target_fps=target_fps)

        # Step 2: Dynamic Anomaly Detection
        has_anomaly, raw_anom_boxes, stats = self.detect_anomalies_and_candidates(frames_dir, sensitivity=sensitivity)

        filtered_boxes = {}
        video_segments = {}
        annotated_video_path = None

        if has_anomaly:
            # Step 3: Robust Temporal Filtering
            filtered_boxes = self.robust_temporal_filter(raw_anom_boxes, num_frames)

            # Step 4: SAM 2 Video Segmentation
            if filtered_boxes:
                video_segments = self.run_sam2_tracking(frames_dir, filtered_boxes, progress_callback=progress_callback)

        # Step 5: Render Annotated Video
        output_video_path = os.path.join(run_dir, f"{video_name}_tracked.mp4")
        annotated_video_path = self.render_annotated_video(frames_dir, video_segments, filtered_boxes, output_video_path, fps=fps)

        # Save artifacts
        pickle_path = os.path.join(run_dir, "segmentations.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(video_segments, f)

        boxes_pickle = os.path.join(run_dir, "anomalous_boxes.pkl")
        with open(boxes_pickle, "wb") as f:
            pickle.dump(filtered_boxes, f)

        elapsed = time.time() - start_time
        summary = {
            "video_name": video_name,
            "input_path": input_path,
            "run_dir": run_dir,
            "num_frames": num_frames,
            "fps": fps,
            "has_anomaly": bool(has_anomaly),
            "num_anomalous_frames": len(filtered_boxes),
            "num_segmented_frames": len(video_segments),
            "annotated_video": annotated_video_path,
            "elapsed_seconds": round(elapsed, 2),
            "stats": stats
        }

        with open(os.path.join(run_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        logging.info(f"Pipeline finished for '{video_name}' in {elapsed:.1f}s. Result: {'ANOMALY DETECTED' if has_anomaly else 'NORMAL'}")
        return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TAO Universal Video Anomaly Detection & SAM 2 Tracking Pipeline")
    parser.add_argument("--input", required=True, help="Path to video file (.mp4/.avi) or frames folder")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Anomaly detection sensitivity multiplier")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to process")
    parser.add_argument("--target-fps", type=float, default=None, help="Target FPS for frame extraction")
    args = parser.parse_args()

    pipeline = UniversalTAOPipeline()
    res = pipeline.process_video(
        args.input,
        run_dir=args.output_dir,
        sensitivity=args.sensitivity,
        max_frames=args.max_frames,
        target_fps=args.target_fps
    )
    print("\n--- Pipeline Summary ---")
    print(json.dumps(res, indent=2))
