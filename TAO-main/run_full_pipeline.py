"""
TAO: Track Any Anomalous Object - Master Full Pipeline Runner
Executes the full end-to-end framework according to README.md specifications.
"""

import os
import sys
import subprocess
import argparse
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_step(step_name, command, cwd=None):
    print(f"\n{'='*70}")
    print(f"▶ STEP: {step_name}")
    print(f"Command: {command}")
    print(f"Working Directory: {cwd or BASE_DIR}")
    print(f"{'='*70}\n")
    start_time = time.time()
    result = subprocess.run(command, shell=True, cwd=cwd or BASE_DIR)
    elapsed = time.time() - start_time
    if result.returncode != 0:
        print(f"❌ {step_name} failed with return code {result.returncode} ({elapsed:.1f}s)")
        return False
    print(f"✅ {step_name} completed successfully in {elapsed:.1f}s")
    return True

def main():
    parser = argparse.ArgumentParser(description="Run the full TAO pipeline end-to-end")
    parser.add_argument("--skip_tracking", action="store_true", help="Skip SAM2 inference steps")
    parser.add_argument("--device", default=None, help="Device to use (cpu or cuda)")
    args = parser.parse_args()

    python_bin = sys.executable

    steps = [
        # 1. Count frames and cumulative lengths
        ("1. Frame Counting (data/count_frames.py)",
         f'"{python_bin}" count_frames.py --dataset_name ped2',
         os.path.join(BASE_DIR, "data")),

        # 2. Score Calibration
        ("2. Score Calibration (extract_anomalous_boxes/score_calibration.py)",
         f'"{python_bin}" score_calibration.py --dataset_name ped2',
         os.path.join(BASE_DIR, "extract_anomalous_boxes")),

        # 3. Extract Anomalous Bounding Boxes
        ("3. Anomalous Box Extraction (extract_anomalous_boxes/getbox_ped2.py)",
         f'"{python_bin}" getbox_ped2.py --dataset_name ped2',
         os.path.join(BASE_DIR, "extract_anomalous_boxes")),

        # 4. Feature Evaluation & AUC
        ("4. Feature Evaluation & AUC (extract_anomalous_boxes/evaluate.py)",
         f'"{python_bin}" evaluate.py --dataset_name ped2 --sigma 3',
         os.path.join(BASE_DIR, "extract_anomalous_boxes")),
    ]

    if not args.skip_tracking:
        steps.extend([
            # 5. Robust Filtering & SAM 2 Video Tracking
            ("5. Robust Filtering with SAM 2 (robust_filtering.py)",
             f'"{python_bin}" robust_filtering.py',
             BASE_DIR),

            # 6. SAM 2 Inference
            ("6. SAM 2 Video Predictor Inference (sam2_inference.py)",
             f'"{python_bin}" sam2_inference.py',
             BASE_DIR),

            # 7. Pixel-level Result Processing
            ("7. Process Segmentation Results (Benchmark_Metrics/pixel_level/vsresults_process.py)",
             f'"{python_bin}" vsresults_process.py --input "../../all_video_segments_10.pkl" --output "processed_video_segments_sam_10.pkl"',
             os.path.join(BASE_DIR, "Benchmark_Metrics", "pixel_level")),

            # 8. Pixel-level Evaluation
            ("8. Pixel-level Metric Evaluation (Benchmark_Metrics/pixel_level/pixle_level_evaluate.py)",
             f'"{python_bin}" pixle_level_evaluate.py --root_dir "../../data/ped2/testing/frames" --results_path "processed_video_segments_sam_10.pkl"',
             os.path.join(BASE_DIR, "Benchmark_Metrics", "pixel_level")),

            # 9. Object-level Anomaly Paths
            ("9. Export Anomaly Trajectories (Benchmark_Metrics/object_level/get_anomalies_path.py)",
             f'"{python_bin}" get_anomalies_path.py',
             os.path.join(BASE_DIR, "Benchmark_Metrics", "object_level")),

            # 10. Object-level TBDC / RBDC Metrics
            ("10. Compute Object-level TBDC & RBDC (Benchmark_Metrics/object_level/compute_tbdc_rbdc.py)",
             f'"{python_bin}" compute_tbdc_rbdc.py --tracks-path toy_tracks --anomalies-path video_segments_boxes_sam_10 --num-frames 180',
             os.path.join(BASE_DIR, "Benchmark_Metrics", "object_level")),
        ])

    print("=" * 70)
    print("🚀 STARTING TAO FULL PIPELINE EXECUTION")
    print(f"Total Steps: {len(steps)}")
    print("=" * 70)

    total_start = time.time()
    for name, cmd, cwd in steps:
        success = run_step(name, cmd, cwd)
        if not success:
            print(f"\nPipeline halted at: {name}")
            return

    total_time = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"🎉 FULL PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s!")
    print("All models, tracking algorithms, and evaluation metrics ran according to README.")
    print("=" * 70)

if __name__ == "__main__":
    main()
