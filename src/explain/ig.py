"""Integrated Gradients [Sundararajan et al. 2017] for the predicted class.

Straight-line path from a mean-gray image (zeros after normalization) to the input, 300 steps, gradients of the
predicted-class logit summed over the path (Riemann sum, right end points).
The result has the shape of the input; positive values are evidence for the class.
"""
from __future__ import annotations

import numpy as np
import torch

from src.config import CFG, DEVICE


def compute_ig(model, input_tensor, steps: int = 300, chunk: int = 50, target_class: int | None = None):
    """Returns (attribution [3, H, W] as numpy, predicted class index)."""
    x = input_tensor.to(DEVICE)
    # A black image is a poor baseline for these networks: the output swings wildly for almost-black images,
    # and the attributions then do not add up to the change in the class score (checked on 4 images).
    baseline = torch.zeros_like(x)
    with torch.no_grad():
        pred = int(model(x).argmax(1)) if target_class is None else target_class
    alphas = torch.linspace(0, 1, steps + 1, device=DEVICE)[1:]
    grad_sum = torch.zeros_like(x)
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk].view(-1, 1, 1, 1)
        path = (baseline + a * (x - baseline)).detach().requires_grad_(True)
        score = model(path)[:, pred].sum()
        grad_sum += torch.autograd.grad(score, path)[0].sum(0, keepdim=True)
    ig = (x - baseline) * grad_sum / steps
    return ig[0].detach().cpu().numpy(), pred
