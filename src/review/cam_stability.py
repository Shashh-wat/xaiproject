"""Stability of a CAM map under image changes, for any CAM method and for a
frozen or fine-tuned classifier. Same images and same changes as
src/robustness/run_robustness.py (20 test images, seed 42).

Usage:
    python -m src.review.cam_stability --model mobilenet_v2 --tag _ft \
        --methods gradcam scorecam eigencam
"""
from __future__ import annotations

import argparse
import random

import pandas as pd
import torch
from tqdm import tqdm

from src.compare_explanations import heatmap_iou
from src.config import CFG, DEVICE
from src.explain.cams import compute_cam
from src.explain.common import load_image_tensor, load_model
from src.data.dataset import build_datasets
from src.robustness.perturbations import PERTURBATIONS

OUT = CFG.outputs_dir / "review"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["mobilenet_v2", "resnet50"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--methods", nargs="+", default=["gradcam"])
    ap.add_argument("--n_images", type=int, default=20)
    ap.add_argument("--top_pct", type=float, default=0.25)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    model, class_names = load_model(args.model, args.tag)
    _, _, test_ds, _ = build_datasets()
    random.seed(42)
    idxs = random.sample(range(len(test_ds.paths)), args.n_images)
    items = [(load_image_tensor(test_ds.paths[i])[0], test_ds.labels[i]) for i in idxs]

    for method in args.methods:
        rows = []
        for k, (x, label) in enumerate(tqdm(items, desc=method)):
            with torch.no_grad():
                p0 = int(model(x.to(DEVICE)).argmax(1))
            h0, _ = compute_cam(model, x, method)
            for name, (fn, strengths) in PERTURBATIONS.items():
                for s in strengths:
                    torch.manual_seed(1000 * k + int(round(abs(s) * 100)))
                    xp = fn(x, s)
                    with torch.no_grad():
                        p1 = int(model(xp.to(DEVICE)).argmax(1))
                    h1, _ = compute_cam(model, xp, method)
                    rows.append({"perturbation": name, "severity": s,
                                 "orig_correct": p0 == label,
                                 "pred_flipped": p1 != p0,
                                 "heatmap_iou": heatmap_iou(h0, h1, args.top_pct)})
        df = pd.DataFrame(rows)
        summ = df.groupby(["perturbation", "severity"]).agg(
            flip_rate=("pred_flipped", "mean"),
            mean_iou=("heatmap_iou", "mean")).reset_index()
        path = OUT / f"stability_{args.model}{args.tag}_{method}.csv"
        summ.to_csv(path, index=False)
        print(f"[stability] {path}")
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
