#!/usr/bin/env python3
"""
Evaluation and Benchmarking Script for YOLO12-P2 and YOLO26-P2 Detectors
========================================================================
Measures:
- Precision, Recall, F1-Score
- mAP@50, mAP@75, mAP@50-95 (COCO standard)
- True Positives (TP), False Positives (FP), False Negatives (FN)
- End-to-end average inference latency (ms/frame)
- 95th percentile (P95) latency (ms/frame)
- Inference throughput (FPS)
- Peak GPU memory allocation (MB)
"""

import os
import sys
import glob
import time
import json
import csv
import argparse
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# Import evaluation metrics from experiments/common
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from experiments.common.metrics import (
    compute_tp_fp_fn,
    calculate_precision_recall_f1,
    evaluate_map
)
from experiments.common.dual_image_utils import load_yolo_ground_truth

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO12-P2 and YOLO26-P2 detectors.")
    parser.add_argument("--family", type=str, default="all", choices=["all", "yolo12_p2", "yolo26_p2"], help="Model family to evaluate")
    parser.add_argument("--variants", type=str, default="n,s,m,l,x", help="Comma-separated variants to evaluate")
    parser.add_argument("--weights-dir", type=str, default="runs/detect", help="Directory where trained runs are stored")
    parser.add_argument("--dataset-dir", type=str, default="1-class-weapon-dataset-2", help="Dataset directory")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Inference device")
    parser.add_argument("--max-images", type=int, default=None, help="Max test images to evaluate (for testing/debugging)")
    parser.add_argument("--csv-output", type=str, default="results/metrics/detector_benchmark_p2.csv", help="Output CSV path")
    parser.add_argument("--json-output", type=str, default="results/metrics/detector_benchmark_p2.json", help="Output JSON path")
    return parser.parse_args()

def get_checkpoint_size_mb(path):
    if os.path.exists(path):
        return round(os.path.getsize(path) / (1024 * 1024), 2)
    return 0.0

def evaluate_p2_checkpoint(model_tag, weights_path, test_images, test_lbl_dir, args):
    print(f"\nBenchmarking Model: {model_tag} ({weights_path})")
    device = torch.device(args.device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(weights_path)
    param_count = sum(p.numel() for p in model.model.parameters())

    # Warmup
    if len(test_images) > 0:
        for _ in range(5):
            _ = model.predict(test_images[0], conf=args.conf_thres, imgsz=args.imgsz, device=args.device, verbose=False)

    latencies = []
    preds_list = []
    targets_list = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for img_path in tqdm(test_images, desc=f"Evaluating {model_tag}"):
        filename = os.path.basename(img_path)
        image_pil = Image.open(img_path).convert("RGB")
        width, height = image_pil.size

        label_file = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(test_lbl_dir, label_file)
        gt_boxes, gt_labels = load_yolo_ground_truth(label_path, width, height)

        pred_boxes = []
        pred_scores = []

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        results = model.predict(
            img_path,
            conf=args.conf_thres,
            iou=args.iou_thres,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False
        )[0]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        latencies.append((t1 - t0) * 1000.0)

        if results.boxes is not None and len(results.boxes) > 0:
            for b in results.boxes:
                cls_id = int(b.cls[0].item())
                if cls_id == 0:  # weapon
                    pred_boxes.append(b.xyxy[0].cpu().numpy().tolist())
                    pred_scores.append(float(b.conf[0].item()))

        tp, fp, fn = compute_tp_fp_fn(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        boxes_t = torch.tensor(pred_boxes, dtype=torch.float32).reshape(-1, 4)
        scores_t = torch.tensor(pred_scores, dtype=torch.float32).reshape(-1)
        labels_t = torch.zeros(len(pred_boxes), dtype=torch.int64)
        preds_list.append({"boxes": boxes_t, "scores": scores_t, "labels": labels_t})

        gt_boxes_t = torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4)
        gt_labels_t = torch.zeros(len(gt_boxes), dtype=torch.int64)
        targets_list.append({"boxes": gt_boxes_t, "labels": gt_labels_t})

    precision, recall, f1 = calculate_precision_recall_f1(total_tp, total_fp, total_fn)
    map_res = evaluate_map(preds_list, targets_list)
    avg_latency = float(np.mean(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    peak_vram = 0.0
    if torch.cuda.is_available():
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    family = "YOLO12-P2" if "12" in model_tag else "YOLO26-P2"
    variant = model_tag.split("_")[0][-1]  # n, s, m, l, x

    return {
        "model": model_tag,
        "family": family,
        "variant": variant,
        "parameters": param_count,
        "checkpoint_mb": get_checkpoint_size_mb(weights_path),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map50": round(map_res["map_50"], 4),
        "map75": round(map_res["map_75"], 4),
        "map50_95": round(map_res["map"], 4),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "fps": round(fps, 2),
        "peak_vram_mb": peak_vram,
        "weights_path": weights_path
    }

def main():
    args = parse_args()

    test_img_dir = os.path.join(args.dataset_dir, "test", "images")
    test_lbl_dir = os.path.join(args.dataset_dir, "test", "labels")

    image_files = sorted(glob.glob(os.path.join(test_img_dir, "*.jpg")) + glob.glob(os.path.join(test_img_dir, "*.png")))
    if args.max_images:
        image_files = image_files[:args.max_images]
    print(f"Total Test Images for Evaluation: {len(image_files)}")

    if args.family == "all":
        families = ["yolo12_p2", "yolo26_p2"]
    else:
        families = [args.family]

    variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    results = []

    for fam in families:
        base_fam = "yolo12" if "12" in fam else "yolo26"
        for var in variants:
            model_tag = f"{base_fam}{var}_p2"
            best_weights = os.path.join(args.weights_dir, model_tag, "weights", "best.pt")

            if not os.path.exists(best_weights) or os.path.getsize(best_weights) == 0:
                print(f"[SKIP] Checkpoint missing or empty (0 bytes): {best_weights}")
                continue

            metrics = evaluate_p2_checkpoint(model_tag, best_weights, image_files, test_lbl_dir, args)
            results.append(metrics)

    if results:
        os.makedirs(os.path.dirname(args.csv_output), exist_ok=True)
        with open(args.csv_output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved CSV benchmark: {args.csv_output}")

        with open(args.json_output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved JSON benchmark: {args.json_output}")

        # Print summary table
        print("\n" + "="*95)
        print(f"{'Model':<12} | {'Params (M)':<10} | {'mAP@50':<8} | {'Precision':<10} | {'Recall':<8} | {'Latency':<10} | {'FPS':<8}")
        print("="*95)
        for r in results:
            print(f"{r['model']:<12} | {r['parameters']/1e6:<10.2f} | {r['map50']:<8.4f} | {r['precision']:<10.4f} | {r['recall']:<8.4f} | {r['latency_ms']:<8.2f} ms | {r['fps']:<8.1f}")
        print("="*95)
    else:
        print("[INFO] No trained checkpoints found to evaluate. Train models first using 'python train_yolo_p2.py'.")

if __name__ == "__main__":
    main()
