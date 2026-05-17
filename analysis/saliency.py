"""
Saliency map and SmoothGrad implementation for PyTorch models.

Vanilla saliency:
    Compute the gradient of the max-output scalar w.r.t. the input pixel tensor.
    Saliency = max over colour channels of |grad|.

SmoothGrad:
    Average vanilla saliency over N runs each with small additive Gaussian noise
    (std=0.1 * (max-min) of input). Reduces noise and highlights stable features.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _array_to_greyscale_b64(arr: np.ndarray) -> str:
    """
    Normalise a float32 2-D array to [0,255], convert to grayscale PNG, return
    base64-encoded string.
    """
    a_min, a_max = arr.min(), arr.max()
    if a_max - a_min > 1e-8:
        norm = (arr - a_min) / (a_max - a_min)
    else:
        norm = np.zeros_like(arr)
    uint8_arr = (norm * 255).astype(np.uint8)
    img = Image.fromarray(uint8_arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _get_scalar_target(output: Any) -> "torch.Tensor | None":
    """Extract a differentiable scalar from whatever the model returns."""
    if isinstance(output, (list, tuple)):
        flat = [o.reshape(-1) for o in output if isinstance(o, torch.Tensor)]
        return torch.cat(flat).max() if flat else None
    if isinstance(output, torch.Tensor):
        return output.reshape(-1).max()
    return None


def _single_saliency(model: "torch.nn.Module", tensor: "torch.Tensor") -> "torch.Tensor":
    """
    Run one forward+backward pass and return the gradient tensor detached on CPU.

    Parameters
    ----------
    model  : eval-mode nn.Module
    tensor : [1, C, H, W] float, requires_grad=True

    Returns
    -------
    grad : [1, C, H, W] float tensor (CPU, detached)
    """
    if tensor.grad is not None:
        tensor.grad.zero_()
    model.zero_grad()

    output = model(tensor)
    target = _get_scalar_target(output)
    if target is None:
        raise RuntimeError("Cannot derive a scalar target from model output.")

    target.backward()
    return tensor.grad.detach().cpu()  # [1, C, H, W]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_saliency(loader: Any, image_np: np.ndarray) -> Dict[str, Any]:
    """
    Compute vanilla saliency and SmoothGrad maps for the loaded model.

    Parameters
    ----------
    loader : PyTorchLoader
        Fully initialised loader (loader.model != None).
    image_np : np.ndarray
        Raw uint8 RGB image array, shape [H, W, 3].

    Returns
    -------
    dict with keys:
        saliency_b64 – base64 PNG, greyscale vanilla saliency map [H, W]
        smooth_b64   – base64 PNG, greyscale SmoothGrad map    [H, W]
    """
    model = loader.model
    if model is None:
        raise RuntimeError("Loader has no model — call loader.load() first.")

    model.eval()
    input_shape = loader._guess_input_shape()

    from ..loaders.pytorch_loader import _preprocess_image
    base_tensor = _preprocess_image(image_np, input_shape)  # [1, C, H, W], no grad yet

    # ------------------------------------------------------------------
    # 1. Vanilla saliency
    # ------------------------------------------------------------------
    tensor = base_tensor.clone().requires_grad_(True)
    grad = _single_saliency(model, tensor)           # [1, C, H, W]
    # Max over colour channels → [H, W]
    saliency_map = grad.abs().max(dim=1)[0].squeeze(0).numpy()  # [H, W]

    # ------------------------------------------------------------------
    # 2. SmoothGrad — 20 noisy runs
    # ------------------------------------------------------------------
    N_RUNS = 20
    NOISE_STD = 0.1

    smooth_accum = np.zeros_like(saliency_map, dtype=np.float64)

    # Noise amplitude relative to input range
    v_min = float(base_tensor.min())
    v_max = float(base_tensor.max())
    noise_sigma = NOISE_STD * (v_max - v_min)

    for _ in range(N_RUNS):
        noise = torch.randn_like(base_tensor) * noise_sigma
        noisy = (base_tensor + noise).requires_grad_(True)

        try:
            g = _single_saliency(model, noisy)       # [1, C, H, W]
            smooth_accum += g.abs().max(dim=1)[0].squeeze(0).numpy()
        except Exception:
            # If a noisy sample fails (e.g. NaN in detection head), skip it
            pass

    smooth_map = (smooth_accum / N_RUNS).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Resize both maps to original image dimensions
    # ------------------------------------------------------------------
    H_orig, W_orig = image_np.shape[:2]

    def _resize_map(m: np.ndarray) -> np.ndarray:
        img_pil = Image.fromarray(
            ((m - m.min()) / (m.max() - m.min() + 1e-8) * 255).astype(np.uint8),
            mode="L"
        )
        return np.array(img_pil.resize((W_orig, H_orig), Image.BILINEAR), dtype=np.float32)

    saliency_resized = _resize_map(saliency_map)
    smooth_resized = _resize_map(smooth_map)

    return {
        "saliency_b64": _array_to_greyscale_b64(saliency_resized),
        "smooth_b64": _array_to_greyscale_b64(smooth_resized),
    }
