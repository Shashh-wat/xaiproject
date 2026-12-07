"""Grad-CAM, Score-CAM and Eigen-CAM through one function.

All three come from the pytorch-grad-cam library and use the same target
layer. Score-CAM [Wang et al. 2020] weights each activation map by the class
score of the image masked with that map, so it needs no gradient. Eigen-CAM
[Muhammad and Yeasin 2020] shows the first principal component of the
activations, so it does not depend on the class.
"""
from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import EigenCAM, GradCAM, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.config import DEVICE

CAM_METHODS = {"gradcam": GradCAM, "scorecam": ScoreCAM, "eigencam": EigenCAM}


def compute_cam(model, input_tensor, method: str = "gradcam",
                target_class: int | None = None):
    """Returns (heatmap [H, W] in [0, 1], predicted class index).

    The target is the predicted class unless target_class is given.
    """
    cls = CAM_METHODS[method]
    cam = cls(model=model, target_layers=[model.get_target_layer()])
    if method == "scorecam":
        cam.batch_size = 64  # read by the library; default is 16
    targets = None
    if target_class is not None:
        targets = [ClassifierOutputTarget(target_class)]
    # Same reason as in gradcam.py: with a frozen backbone the input must
    # require a gradient or Grad-CAM's hook receives nothing.
    x = input_tensor.to(DEVICE).clone().requires_grad_(True)
    heat = cam(input_tensor=x, targets=targets)[0]
    with torch.no_grad():
        pred_idx = int(model(x).argmax(1).item())
    return np.asarray(heat), pred_idx
