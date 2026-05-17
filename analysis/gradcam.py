"""
GradCAM implementation for PyTorch models.

Produces a class activation map by:
  1. Hooking the last Conv2d layer to capture its output activations.
  2. Running a forward pass to get the model's top prediction.
  3. Back-propagating from that scalar score to get gradients at the conv layer.
  4. Global-average-pooling the gradients across spatial dims → per-channel weights.
  5. Weighted sum of activation channels + ReLU + normalize → CAM.
  6. Rendering as a jet-colourmap heatmap and as a 50% alpha overlay on the input.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _numpy_to_b64_png(arr: np.ndarray, mode: str = "RGB") -> str:
    """Encode a uint8 numpy array to a base64 PNG string."""
    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _apply_jet_colormap(grey: np.ndarray) -> np.ndarray:
    """
    Apply matplotlib-style jet colormap to a [0,1] float array.
    Returns uint8 RGB array of same H×W shape.
    Pure numpy — no matplotlib dependency.
    """
    # Clamp
    g = np.clip(grey, 0.0, 1.0)

    r = np.clip(1.5 - np.abs(4.0 * g - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * g - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * g - 1.0), 0.0, 1.0)

    rgb = np.stack([r, green, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def _describe_region(cam_norm: np.ndarray) -> str:
    """
    Produce a plain-English caption describing where the peak attention lies.

    cam_norm: float32 array in [0,1] of shape [H, W].
    """
    H, W = cam_norm.shape
    # Find centre-of-mass of the heatmap
    total = cam_norm.sum() + 1e-8
    ys = np.arange(H)
    xs = np.arange(W)
    cy = float((cam_norm * ys[:, None]).sum() / total)
    cx = float((cam_norm * xs[None, :]).sum() / total)

    rel_y = cy / H  # 0 = top, 1 = bottom
    rel_x = cx / W  # 0 = left, 1 = right

    vert = "top" if rel_y < 0.4 else ("bottom" if rel_y > 0.6 else "centre")
    horiz = "left" if rel_x < 0.4 else ("right" if rel_x > 0.6 else "")

    if horiz:
        region = f"{vert}-{horiz}" if vert != "centre" else horiz
    else:
        region = vert if vert != "centre" else "central"

    # Peak intensity gives a confidence hint
    peak = float(cam_norm.max())
    confidence = "strongly" if peak > 0.8 else ("moderately" if peak > 0.5 else "slightly")

    return (
        f"The model {confidence} focused on the {region} region of the image "
        f"when making its prediction."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_gradcam(loader: Any, image_np: np.ndarray) -> Dict[str, Any]:
    """
    Compute GradCAM for the last Conv2d layer of the model held by *loader*.

    Parameters
    ----------
    loader : PyTorchLoader
        A fully loaded PyTorchLoader instance (loader.model must be non-None).
    image_np : np.ndarray
        Raw input image as a uint8 [H, W, 3] RGB numpy array.

    Returns
    -------
    dict with keys:
        heatmap_b64  – base64 PNG of the jet-coloured GradCAM heatmap
        overlay_b64  – base64 PNG of the 50 % alpha heatmap overlay on the input
        target_layer – dot-separated name of the Conv2d layer used
        caption      – plain-English description of where attention fell
    """
    model: nn.Module = loader.model
    if model is None:
        raise RuntimeError("Loader has no model — call loader.load() first.")

    # ------------------------------------------------------------------
    # 1. Find the LAST Conv2d in _layer_map (preserving _layer_order)
    # ------------------------------------------------------------------
    target_name: Optional[str] = None
    target_module: Optional[nn.Module] = None

    for name in loader._layer_order:
        module = loader._layer_map[name]
        if isinstance(module, nn.Conv2d):
            target_name = name
            target_module = module

    if target_name is None or target_module is None:
        raise RuntimeError("No Conv2d layer found in the model.")

    # ------------------------------------------------------------------
    # 2. Register hooks
    # ------------------------------------------------------------------
    saved_activation: Dict[str, torch.Tensor] = {}
    saved_gradient: Dict[str, torch.Tensor] = {}

    def fwd_hook(mod: nn.Module, inp: Tuple, out: torch.Tensor) -> None:
        saved_activation["act"] = out  # keep computational graph

    def bwd_hook(mod: nn.Module, grad_in: Tuple, grad_out: Tuple) -> None:
        if grad_out and isinstance(grad_out[0], torch.Tensor):
            saved_gradient["grad"] = grad_out[0].detach().cpu()

    fwd_handle = target_module.register_forward_hook(fwd_hook)
    bwd_handle = target_module.register_full_backward_hook(bwd_hook)

    # ------------------------------------------------------------------
    # 3. Preprocess image & forward pass
    # ------------------------------------------------------------------
    model.eval()
    input_shape = loader._guess_input_shape()

    # Import the shared pre-processing helper from the loader module
    from ..loaders.pytorch_loader import _preprocess_image
    tensor = _preprocess_image(image_np, input_shape)
    tensor.requires_grad_(True)

    _backward_ok = False
    try:
        output = model(tensor)

        # Derive a scalar target (max logit / detection score)
        if isinstance(output, (list, tuple)):
            flat = [o.reshape(-1) for o in output if isinstance(o, torch.Tensor)]
            target_scalar = torch.cat(flat).max() if flat else None
        elif isinstance(output, torch.Tensor):
            target_scalar = output.reshape(-1).max()
        else:
            target_scalar = None

        if target_scalar is None:
            raise RuntimeError("Could not derive a scalar target from model output.")

        # 4. Backward (may fail for detection / non-differentiable models)
        _backward_ok = False
        try:
            model.zero_grad()
            target_scalar.backward()
            _backward_ok = True
        except Exception:
            pass   # fall back to activation-only CAM below

    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    # ------------------------------------------------------------------
    # 5. Compute GradCAM
    # ------------------------------------------------------------------
    act: torch.Tensor = saved_activation.get("act")
    grad: Optional[torch.Tensor] = saved_gradient.get("grad")

    if act is None:
        raise RuntimeError("Forward hook did not capture activation.")

    act_np = act.detach().cpu().numpy()[0]   # [C, H_f, W_f]

    if grad is not None and _backward_ok:
        # Standard GradCAM — gradient-weighted activations
        grad_np = grad.numpy()[0]               # [C, H_f, W_f]
        weights = grad_np.mean(axis=(1, 2))     # [C]
        cam = np.einsum("c,chw->hw", weights, act_np)
    else:
        # Activation-only CAM (gradient-free fallback)
        cam = act_np.mean(axis=0)               # mean over channels → [H_f, W_f]

    # ReLU
    cam = np.maximum(cam, 0.0)

    # Normalise to [0, 1]
    cam_max = cam.max()
    if cam_max > 1e-8:
        cam = cam / cam_max
    else:
        cam = np.zeros_like(cam)

    # ------------------------------------------------------------------
    # 6. Resize CAM to original image dimensions & render
    # ------------------------------------------------------------------
    H_orig, W_orig = image_np.shape[:2]

    cam_pil = Image.fromarray((cam * 255).astype(np.uint8), mode="L")
    cam_resized = np.array(
        cam_pil.resize((W_orig, H_orig), Image.BILINEAR), dtype=np.float32
    ) / 255.0  # back to [0,1]

    # Jet colourmap heatmap
    heatmap_rgb = _apply_jet_colormap(cam_resized)  # [H, W, 3] uint8

    # 50 % alpha overlay on original image
    original_rgb = image_np[:, :, :3].astype(np.float32)
    heatmap_f = heatmap_rgb.astype(np.float32)
    overlay_rgb = np.clip(0.5 * original_rgb + 0.5 * heatmap_f, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # 7. Encode to base64 PNG
    # ------------------------------------------------------------------
    heatmap_b64 = _numpy_to_b64_png(heatmap_rgb, mode="RGB")
    overlay_b64 = _numpy_to_b64_png(overlay_rgb, mode="RGB")

    caption = _describe_region(cam_resized)

    return {
        "heatmap_b64": heatmap_b64,
        "overlay_b64": overlay_b64,
        "target_layer": target_name,
        "caption": caption,
    }
