#!/usr/bin/env python3
# Copyright 2020 - 2022 MONAI Consortium (adapted)
# Licensed under the Apache License, Version 2.0

import argparse
import os
from functools import partial

import numpy as np
import torch
import nibabel as nib
from tqdm import tqdm

import time

from utils.data_utils import get_loader

from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.utils import one_hot
from monai.utils.enums import MetricReduction
from monai.data import decollate_batch

def get_parser():
    parser = argparse.ArgumentParser(description="2D Swin UNETR evaluation on MLIA-style brain MRI dataset")

    # --- Data / split config ---
    parser.add_argument(
        "--data_dir",
        default="../../../Segmentation_data/",
        type=str,
        help="dataset root containing Training/Testing",
    )
    parser.add_argument("--json_list", default="", type=str,
                        help="optional dataset json file (overrides auto-discovery)")
    parser.add_argument("--fold", default=0, type=int, help="data fold (if using MLIA split)")
    parser.add_argument("--num_folds", default=5, type=int, help="number of folds for MLIA split when json is absent")
    parser.add_argument("--seed", default=42, type=int, help="random seed for MLIA split when json is absent")

    # --- Model / checkpoint ---
    parser.add_argument("--pretrained_dir", default="./runs/mlia_run", type=str, help="directory with model checkpoint")
    parser.add_argument("--pretrained_model_name", default="model.pt", type=str, help="checkpoint filename")
    parser.add_argument("--feature_size", default=48, type=int, help="SwinUNETR feature size")
    parser.add_argument("--in_channels", default=1, type=int, help="number of input channels (1 for grayscale MRI)")
    parser.add_argument("--out_channels", default=4, type=int, help="number of output classes (BG + 3 regions)")
    parser.add_argument("--spatial_dims", default=2, type=int, help="spatial dims (must be 2 for this setup)")
    parser.add_argument("--roi_x", default=96, type=int, help="ROI size in x direction")
    parser.add_argument("--roi_y", default=96, type=int, help="ROI size in y direction")
    parser.add_argument("--window_size", default=7, type=int, help="window size")
    parser.add_argument("--patch_size", default=2, type=int, help="patch size")
    parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")

    # --- Data loader / transforms args (must match main.py so data_utils works) ---
    parser.add_argument("--workers", default=4, type=int, help="number of DataLoader workers")
    parser.add_argument("--distributed", action="store_true", help="(unused here, for API compatibility)")
    parser.add_argument("--batch_size", default=1, type=int, help="batch size (should stay 1 for 2D slices)")
    parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="(ignored in test mode, but required by data_utils)")
    parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="(ignored in test mode, but required)")
    parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="(ignored in test mode, but required)")
    parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="(ignored in test mode, but required)")
    parser.add_argument("--pseudo_3d_depth", default=32, type=int, help="(unused for 2D, kept for compatibility)")
    parser.add_argument("--roi_z", default=32, type=int, help="(unused for 2D, kept for compatibility)")

    # --- Output ---
    parser.add_argument("--exp_name", default="mlia_eval", type=str, help="name for output folder under ./outputs")
    parser.add_argument("--save_predictions", action="store_true",
                        help="if set, save predicted segmentations as NIfTI files")

    return parser


def build_model(args, device):
    # Check divisibility for SwinUNETR patch hierarchy
    required_div = 32
    for dim_name, dim_size in zip(["roi_x", "roi_y"], [args.roi_x, args.roi_y]):
        if dim_size % required_div != 0:
            raise ValueError(
                f"{dim_name}={dim_size} must be divisible by {required_div} for SwinUNETR (e.g., 96x96)."
            )

    model = SwinUNETR(
        img_size=(args.roi_x, args.roi_y),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        spatial_dims=args.spatial_dims,
        use_checkpoint=False,
        window_size_val=args.window_size,
        patch_size_val=args.patch_size,
    )
    ckpt_path = os.path.join(args.pretrained_dir, args.pretrained_model_name)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)  # handle both full dict or raw state_dict
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main():
    parser = get_parser()
    args = parser.parse_args()

    # --- Setup device / test mode ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.test_mode = True  # tells get_loader() to build a test loader

    # --- Output dir ---
    output_dir = os.path.join("./outputs", args.exp_name)
    os.makedirs(output_dir, exist_ok=True)

    # --- Data loader (only test loader returned in test_mode) ---
    test_loader = get_loader(args)

    # --- Build model & inferer ---
    model = build_model(args, device)
    model_inferer = partial(
        sliding_window_inference,
        roi_size=[args.roi_x, args.roi_y],
        sw_batch_size=1,
        predictor=model,
        overlap=args.infer_overlap,
    )

    # --- Metrics (4 classes: BG, C1, C2, C3) ---
    num_classes = args.out_channels
    dice_metric = DiceMetric(
        include_background=True,
        reduction=MetricReduction.MEAN_BATCH,  # mean over batch, keep per-class
        get_not_nans=True,
    )
    hd95_metric = HausdorffDistanceMetric(
        include_background=True,
        percentile=95,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )

    inference_times = []

    # --- Eval loop ---
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            images = batch["image"].to(device)         # (B,1,96,96)
            labels = batch["label"].to(device)         # (B,1,96,96), integer labels 0..3
            meta   = batch["image_meta_dict"]

            start_time = time.time()
            # Forward pass with sliding window inference
            logits = model_inferer(images)             # (B,4,96,96)
            probs  = torch.softmax(logits, dim=1)      # multi-class probabilities

            # Predicted label map (B,1,H,W)
            preds = torch.argmax(probs, dim=1, keepdim=True)

            end_time = time.time()
            inference_time = end_time - start_time
            inference_times.append(inference_time)
            print(f"Batch {i+1}/{len(test_loader)} inference time: {inference_time:.2f} seconds")


            # One-hot for metrics: (B,4,H,W)
            preds_ohe = one_hot(preds, num_classes=num_classes)
            labels_ohe = one_hot(labels, num_classes=num_classes)

            # Decollate into list of single-sample tensors for MONAI metrics
            preds_list = decollate_batch(preds_ohe)
            labels_list = decollate_batch(labels_ohe)

            dice_metric(y_pred=preds_list, y=labels_list)
            hd95_metric(y_pred=preds_list, y=labels_list)

            # Optionally save prediction as NIfTI for future visualization
            if args.save_predictions:
                # We save a 2D label map as a 3D volume with singleton depth
                # - Take first sample in batch (since batch_size=1)
                pred_np = preds[0, 0].detach().cpu().numpy().astype(np.uint8)  # (H,W)
                pred_3d = pred_np[None, ...]  # (1,H,W) - NIfTI expects (X,Y,Z)

                # Use identity affine (no physical spacing/orientation info)
                affine = np.eye(4, dtype=np.float32)

                # Build filename from source meta
                src_name = os.path.basename(meta["filename_or_obj"][0])
                stem = os.path.splitext(src_name)[0]
                out_name = f"{stem}_pred.nii.gz"
                out_path = os.path.join(output_dir, out_name)
                nib.save(nib.Nifti1Image(pred_3d, affine), out_path)

    # --- Aggregate metrics ---
    dice_vals, dice_not_nans = dice_metric.aggregate()
    hd95_vals, hd95_not_nans = hd95_metric.aggregate()

    dice_metric.reset()
    hd95_metric.reset()

    # dice_vals: shape (num_classes,)
    dice_np = dice_vals.cpu().numpy()
    hd95_np = hd95_vals.cpu().numpy()

    class_names = ["BG", "Class 1", "Class 2", "Class 3"]
    print("\n========== Test Metrics ==========")
    for c in range(num_classes):
        print(
            f"{class_names[c]:>7}: "
            f"Dice = {dice_np[c]:.4f}, "
            f"HD95 = {hd95_np[c]:.2f}"
        )
    print("==================================")
    print(f"Mean Dice (all classes): {dice_np.mean():.4f}")
    print(f"Mean HD95 (all classes): {hd95_np.mean():.2f}")
    avg_inference_time = sum(inference_times) / len(inference_times)
    print(f"Average inference time per image: {avg_inference_time:.2f} seconds")
    print(f"\nPredictions saved under: {output_dir} (if --save_predictions was used)")


if __name__ == "__main__":
    main()
