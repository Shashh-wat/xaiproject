"""How much do explanation methods agree on the same images?

Caches a 64 x 64 map per method per image (same reduction as
src/correlate/maps.py: evidence for the predicted class, scaled to [0, 1]),
then reports for every pair of methods the Pearson correlation of the maps of
one image, the same for different images, and the share of images whose
nearest map in the other method belongs to the same image.

Usage:
    python -m src.review.cam_agreement --name pv_ft --model mobilenet_v2 \
        --tag _ft --images outputs/review/images_pv60.json \
        --methods gradcam scorecam eigencam shap lime
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.config import CFG, DEVICE
from src.correlate.link import raw_embed
from src.correlate.maps import normalize01, resize_map
from src.explain.cams import compute_cam
from src.explain.common import load_image_tensor, load_model
from src.explain.ig import compute_ig
from src.explain.lime_explain import compute_lime_dense
from src.explain.shap_explain import compute_shap, sample_background

OUT = CFG.outputs_dir / "review"
OLD = CFG.outputs_dir / "correlate" / "maps"
CAMS = ("gradcam", "scorecam", "eigencam")


def build_maps(name, model, class_names, items, methods, lime_samples,
               reuse_old, model_name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    background = sample_background(n=30) if "shap" in methods else None
    preds = []
    for i, it in enumerate(tqdm(items, desc=name)):
        tensor, rgb = load_image_tensor(it["path"])
        with torch.no_grad():
            preds.append(class_names[int(model(tensor.to(DEVICE)).argmax(1))])
        for m in methods:
            f = d / f"{m}_{i:04d}.npy"
            if f.exists():
                continue
            old = OLD / f"{model_name}_{i:04d}_{m}.npy"
            if reuse_old and old.exists() and m in ("gradcam", "shap", "lime"):
                shutil.copy(old, f)
                continue
            if m in CAMS:
                heat, _ = compute_cam(model, tensor, m)
                arr = resize_map(normalize01(heat), 64)
            elif m == "ig":
                attr, _ = compute_ig(model, tensor)
                arr = resize_map(normalize01(np.maximum(attr.sum(0), 0)), 64)
            elif m == "shap":
                attr, _ = compute_shap(model, tensor, background)
                arr = resize_map(normalize01(np.maximum(attr, 0)), 64)
            elif m == "lime":
                attr, _ = compute_lime_dense(model, rgb, class_names,
                                             num_samples=lime_samples)
                arr = resize_map(normalize01(np.maximum(attr, 0)), 64)
            else:
                raise ValueError(m)
            np.save(f, arr)
    return preds


def analyse(name, methods, n, preds, items):
    d = OUT / name
    maps = {m: np.stack([np.load(d / f"{m}_{i:04d}.npy") for i in range(n)])
            for m in methods}
    emb = {m: raw_embed(maps[m]) for m in methods}
    res = {"n_images": n, "chance_top1": 1 / n, "pairs": {}}
    true = [it.get("true_class") for it in items]
    known = [(p, t) for p, t in zip(preds, true) if t]
    if known:
        res["accuracy_on_images"] = sum(p == t for p, t in known) / len(known)
    off = ~np.eye(n, dtype=bool)
    for a, b in itertools.combinations(methods, 2):
        sim = emb[a] @ emb[b].T
        top = [float(np.argmax(sim[i]) == i) for i in range(n)]
        top_r = [float(np.argmax(sim[:, i]) == i) for i in range(n)]
        res["pairs"][f"{a}-{b}"] = {
            "pearson_same_image": float(np.mean(np.diag(sim))),
            "pearson_other_images": float(sim[off].mean()),
            "top1_same_image": float((np.mean(top) + np.mean(top_r)) / 2),
        }
    path = OUT / f"agreement_{name}.json"
    json.dump(res, open(path, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print(f"[agreement] {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, choices=["mobilenet_v2", "resnet50"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--images", required=True, help="JSON list of {path, true_class}")
    ap.add_argument("--methods", nargs="+", default=list(CAMS))
    ap.add_argument("--lime_samples", type=int, default=150)
    ap.add_argument("--reuse_old", action="store_true",
                    help="copy cached Grad-CAM/SHAP/LIME maps of outputs/correlate")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.load(open(args.images))
    model, class_names = load_model(args.model, args.tag)
    preds = build_maps(args.name, model, class_names, items, args.methods,
                       args.lime_samples, args.reuse_old, args.model)
    analyse(args.name, args.methods, len(items), preds, items)


if __name__ == "__main__":
    main()
