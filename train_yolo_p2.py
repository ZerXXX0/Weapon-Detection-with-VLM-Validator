#!/usr/bin/env python3
"""
Training Pipeline for YOLO12-P2 and YOLO26-P2 Object Detectors
==============================================================
Supports all variants (n, s, m, l, x) for both model families.
Features:
- Custom P2 high-resolution detection head (P2/4, stride 4, 160x160 at 640 imgsz)
- Automatic backbone transfer learning from base pretrained checkpoints
- Dynamic Out-Of-Memory (OOM) handling with automatic batch halving
- Automatic post-training evaluation on the unified test split
- Standardized logging to CSV and JSON
"""

import os
import sys
import gc
import csv
import time
import argparse
import torch
import cv2
cv2.setNumThreads(0)
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO12-P2 and YOLO26-P2 detectors with P2 high-resolution heads.")
    parser.add_argument(
        "--family",
        type=str,
        default="all",
        choices=["all", "yolo12_p2", "yolo26_p2"],
        help="Model family to train: 'yolo12_p2', 'yolo26_p2', or 'all' (default: all)"
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="n,s,m,l,x",
        help="Comma-separated variants to train (default: n,s,m,l,x)"
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution (default: 640)")
    parser.add_argument("--batch", type=int, default=None, help="Global batch size override (if None, uses per-variant defaults)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (e.g. 0, cuda)")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (default: 0 for Windows stability)")
    parser.add_argument("--dataset-dir", type=str, default="1-class-weapon-dataset-2", help="Dataset directory")
    parser.add_argument("--data-yaml", type=str, default="", help="Path to data.yaml (defaults to dataset-dir/data.yaml)")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from scratch without transferring base backbone weights")
    parser.add_argument("--csv-output", type=str, default="results/metrics/test_results_yolo_p2.csv", help="Path to save evaluation CSV")
    parser.add_argument("--dry-run", action="store_true", help="Instantiate models and test configuration without running full training")
    return parser.parse_args()

def get_default_batch(family, variant):
    """Initial batch sizes before any dynamic OOM halving."""
    if family == "yolo26_p2":
        defaults = {"n": 32, "s": 16, "m": 16, "l": 8, "x": 4}
    else:  # yolo12_p2
        defaults = {"n": 16, "s": 16, "m": 8, "l": 4, "x": 2}
    return defaults.get(variant, 16)

def ensure_scale_yaml(family, variant):
    """
    Ensures scale-specific YAML exists in configs/models/
    so Ultralytics can parse the scale identifier directly from the filename.
    """
    os.makedirs("configs/models", exist_ok=True)
    base_family = "yolo12" if "12" in family else "yolo26"
    template_path = f"configs/models/{base_family}-p2.yaml"
    scale_yaml_path = f"configs/models/{base_family}{variant}-p2.yaml"

    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Base architecture template not found: {template_path}")

    # Write scale-specific yaml
    with open(template_path, "r", encoding="utf-8") as f_in:
        content = f_in.read()
    with open(scale_yaml_path, "w", encoding="utf-8") as f_out:
        f_out.write(content)

    return scale_yaml_path

def get_base_pretrained_weights(family, variant):
    """Path to standard base pretrained weights for backbone transfer learning."""
    base_name = f"yolo12{variant}.pt" if "12" in family else f"yolo26{variant}.pt"
    if os.path.exists(base_name):
        return base_name
    return ""

def train_one_p2_model(family, variant, data_yaml_path, args):
    base_family = "yolo12" if "12" in family else "yolo26"
    model_tag = f"{base_family}{variant}_p2"
    scale_yaml = ensure_scale_yaml(family, variant)
    initial_batch = args.batch if args.batch is not None else get_default_batch(family, variant)
    pretrained_weights = "" if args.no_pretrained else get_base_pretrained_weights(family, variant)

    print("\n" + "="*80)
    print(f" CONFIGURING: {model_tag.upper()} ({family.upper()}, Variant: {variant.upper()})")
    print(f" Architecture YAML : {scale_yaml}")
    print(f" Pretrained Weights: {pretrained_weights if pretrained_weights else 'None (Training from scratch)'}")
    print(f" Target Run Name   : runs/detect/{model_tag}")
    print(f" Initial Batch Size: {initial_batch}")
    print("="*80)

    if args.dry_run:
        print(f"[DRY-RUN] Instantiating {model_tag}...")
        model = YOLO(scale_yaml)
        if pretrained_weights:
            model.load(pretrained_weights)
        param_count = sum(p.numel() for p in model.model.parameters())
        print(f"[DRY-RUN] Successfully verified {model_tag}! Total parameters: {param_count:,}")
        return None, initial_batch, param_count

    batch = initial_batch
    while batch >= 1:
        print(f"\nAttempting training of {model_tag} with batch_size={batch}...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            model = YOLO(scale_yaml)
            if pretrained_weights:
                print(f"Transferring matching backbone weights from {pretrained_weights}...")
                model.load(pretrained_weights)

            model.train(
                data=data_yaml_path,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=batch,
                name=model_tag,
                device=args.device,
                exist_ok=True,
                workers=args.workers,
                save=True,
                plots=True
            )
            print(f"\nTraining completed successfully for {model_tag} with batch={batch}.")
            return model, batch, sum(p.numel() for p in model.model.parameters())

        except Exception as e:
            err = str(e).lower()
            if "out of memory" in err or "cuda oom" in err or "oom" in err:
                new_batch = batch // 2
                print(f"\n[WARNING] CUDA Out of Memory on {model_tag} with batch={batch}.")
                if new_batch < 1:
                    print(f"[ERROR] Batch size cannot be reduced below 1 for {model_tag}.")
                    raise RuntimeError(f"OOM at batch=1 for {model_tag}") from e
                print(f"Reducing batch size: {batch} -> {new_batch} and retrying...\n")
                batch = new_batch
                if "model" in locals():
                    del model
            else:
                raise e

def evaluate_p2_model(family, variant, data_yaml_path, args, param_count):
    base_family = "yolo12" if "12" in family else "yolo26"
    model_tag = f"{base_family}{variant}_p2"
    best_weights = os.path.join("runs", "detect", model_tag, "weights", "best.pt")

    if not os.path.exists(best_weights):
        print(f"[WARNING] Checkpoint not found at {best_weights}. Skipping post-training test evaluation.")
        return None

    print(f"\nEvaluating {model_tag} on unified 'test' split ({best_weights})...")
    eval_model = YOLO(best_weights)

    val_batch = 16
    while val_batch >= 1:
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            t0 = time.time()
            metrics = eval_model.val(
                data=data_yaml_path,
                split="test",
                imgsz=args.imgsz,
                batch=val_batch,
                device=args.device,
                workers=args.workers
            )
            eval_time = time.time() - t0
            d = metrics.results_dict

            res = {
                "model": model_tag,
                "family": family,
                "variant": variant,
                "precision": round(float(d.get("metrics/precision(B)", 0.0)), 4),
                "recall": round(float(d.get("metrics/recall(B)", 0.0)), 4),
                "map50": round(float(d.get("metrics/mAP50(B)", 0.0)), 4),
                "map50_95": round(float(d.get("metrics/mAP50-95(B)", 0.0)), 4),
                "map75": round(float(metrics.box.map75), 4) if hasattr(metrics, "box") and hasattr(metrics.box, "map75") else 0.0,
                "f1_score": round(2 * (float(d.get("metrics/precision(B)", 0.0)) * float(d.get("metrics/recall(B)", 0.0))) / 
                                  max(1e-6, (float(d.get("metrics/precision(B)", 0.0)) + float(d.get("metrics/recall(B)", 0.0)))), 4),
                "params": param_count,
                "weights_path": best_weights
            }
            return res
        except Exception as eval_e:
            err = str(eval_e).lower()
            if "out of memory" in err or "oom" in err:
                val_batch //= 2
                print(f"OOM during evaluation. Halving val_batch to {val_batch}...")
            else:
                print(f"[ERROR] Evaluation failed for {model_tag}: {eval_e}")
                return None

def main():
    args = parse_args()

    # Determine dataset data.yaml
    if args.data_yaml and os.path.exists(args.data_yaml):
        data_yaml = os.path.abspath(args.data_yaml)
    else:
        data_yaml = os.path.abspath(os.path.join(args.dataset_dir, "data.yaml"))

    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml}")
    print(f"Using Dataset Configuration: {data_yaml}")

    # Parse target families
    if args.family == "all":
        families = ["yolo12_p2", "yolo26_p2"]
    else:
        families = [args.family]

    variants = [v.strip().lower() for v in args.variants.split(",") if v.strip()]
    print(f"Families to train : {families}")
    print(f"Variants to train : {variants}")

    os.makedirs(os.path.dirname(args.csv_output), exist_ok=True)
    all_eval_results = []

    for fam in families:
        for var in variants:
            try:
                model, final_batch, param_count = train_one_p2_model(fam, var, data_yaml, args)
                if not args.dry_run:
                    eval_metrics = evaluate_p2_model(fam, var, data_yaml, args, param_count)
                    if eval_metrics:
                        all_eval_results.append(eval_metrics)
            except Exception as e:
                print(f"\n[FATAL ERROR] Failed training {fam} variant {var}: {e}\n")

    if all_eval_results:
        file_exists = os.path.exists(args.csv_output)
        with open(args.csv_output, "a" if file_exists else "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_eval_results[0].keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerows(all_eval_results)
        print(f"\nSaved test evaluation metrics to: {args.csv_output}")

    print("\n" + "="*80)
    print(" P2 EXPERIMENT RUN FINISHED")
    print("="*80)

if __name__ == "__main__":
    main()
