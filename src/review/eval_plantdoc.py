"""Accuracy of our PlantVillage classifiers on PlantDoc field photographs.

PlantDoc (Singh et al., 2020) has 27 classes of web photographs. Only the
folders below map onto our 15 classes (healthy potato and tomato target spot
have no PlantDoc folder). Images from the PlantDoc train and test folders are
all new to our models. Writes a JSON list of images for cam_agreement.py.

Usage:
    python -m src.review.eval_plantdoc --model mobilenet_v2 --tag "" --tag _ft
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from src.config import CFG, DEVICE
from src.explain.common import load_image_tensor, load_model

ROOT = Path.home() / ".cache/kagglehub/datasets/nirmalsankalana/plantdoc-dataset/versions/7"
MAP = {
    "Bell_pepper_leaf": "Pepper__bell___healthy",
    "Bell_pepper_leaf_spot": "Pepper__bell___Bacterial_spot",
    "Potato_leaf_early_blight": "Potato___Early_blight",
    "Potato_leaf_late_blight": "Potato___Late_blight",
    "Tomato_leaf": "Tomato_healthy",
    "Tomato_leaf_bacterial_spot": "Tomato_Bacterial_spot",
    "Tomato_Early_blight_leaf": "Tomato_Early_blight",
    "Tomato_leaf_late_blight": "Tomato_Late_blight",
    "Tomato_mold_leaf": "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato_Septoria_leaf_spot",
    "Tomato_two_spotted_spider_mites_leaf": "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_leaf_yellow_virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_leaf_mosaic_virus": "Tomato__Tomato_mosaic_virus",
}
OUT = CFG.outputs_dir / "review"


def all_items():
    items = []
    for split in ("train", "test"):
        for folder, cls in MAP.items():
            for p in sorted((ROOT / split / folder).glob("*")):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    items.append({"path": str(p), "true_class": cls})
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mobilenet_v2")
    ap.add_argument("--tags", nargs="+", default=["", "_ft"])
    ap.add_argument("--n_agreement", type=int, default=60)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    items = all_items()
    print(f"[plantdoc] {len(items)} matched images")
    print(Counter(i["true_class"] for i in items))
    random.seed(42)
    sub = random.sample(items, args.n_agreement)
    if args.model == "mobilenet_v2":   # the 60-image list is shared by all models; written once
        json.dump(sub, open(OUT / "images_plantdoc60.json", "w"), indent=1)

    res = {"n_images": len(items),
           "per_class_n": dict(Counter(i["true_class"] for i in items))}
    for tag in args.tags:
        model, names = load_model(args.model, tag)
        correct, per = 0, {}
        for it in items:
            x, _ = load_image_tensor(it["path"])
            with torch.no_grad():
                pred = names[int(model(x.to(DEVICE)).argmax(1))]
            ok = pred == it["true_class"]
            correct += ok
            c = per.setdefault(it["true_class"], [0, 0])
            c[0] += ok
            c[1] += 1
        res[f"accuracy{tag or '_frozen'}"] = correct / len(items)
        res[f"per_class{tag or '_frozen'}"] = {k: v[0] / v[1] for k, v in per.items()}
        print(f"[plantdoc] {args.model}{tag}: accuracy {correct / len(items):.4f}")
    name = "plantdoc_accuracy.json" if args.model == "mobilenet_v2" else f"plantdoc_accuracy_{args.model}.json"
    json.dump(res, open(OUT / name, "w"), indent=2)


if __name__ == "__main__":
    main()
