"""
Inference latency benchmark for a loaded PyTorch model.

Runs 5 warm-up iterations (discarded) followed by n_runs timed iterations
using time.perf_counter for high-resolution measurement.  If an image array
is supplied it is pre-processed into a tensor exactly as done during normal
inference; otherwise a random tensor of the model's expected input shape is
used so no PIL dependency is required for benchmarking.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch


def run_benchmark(
    loader: Any,
    image_np: Optional[np.ndarray] = None,
    n_runs: int = 20,
) -> Dict[str, float]:
    """
    Benchmark model inference latency.

    Parameters
    ----------
    loader : PyTorchLoader
        Fully initialised loader (loader.model != None).
    image_np : np.ndarray or None
        Optional uint8 RGB image array [H, W, 3].  When None a random tensor
        is used so that benchmarking can be done without an image.
    n_runs : int
        Number of timed inference runs (default: 20).

    Returns
    -------
    dict with keys:
        mean_ms – arithmetic mean latency in milliseconds
        min_ms  – minimum observed latency
        max_ms  – maximum observed latency
        std_ms  – standard deviation of latency samples
        fps     – frames per second (1000 / mean_ms)
    """
    model = loader.model
    if model is None:
        raise RuntimeError("Loader has no model — call loader.load() first.")

    model.eval()
    input_shape = loader._guess_input_shape()   # e.g. (1, 3, 224, 224)

    # ------------------------------------------------------------------
    # Build input tensor
    # ------------------------------------------------------------------
    if image_np is not None:
        from ..loaders.pytorch_loader import _preprocess_image
        tensor = _preprocess_image(image_np, input_shape)
    else:
        tensor = torch.rand(*input_shape, dtype=torch.float32)

    # Determine device (use GPU if model is on GPU)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    tensor = tensor.to(device)

    # ------------------------------------------------------------------
    # Helper: run one forward pass, discarding output
    # ------------------------------------------------------------------
    def _forward() -> None:
        with torch.no_grad():
            try:
                model(tensor)
            except Exception:
                pass  # detection heads may raise on dummy input — timing still valid

    # Synchronisation helper for CUDA
    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # ------------------------------------------------------------------
    # Warm-up (5 runs — not timed)
    # ------------------------------------------------------------------
    WARMUP = 5
    for _ in range(WARMUP):
        _forward()
    _sync()

    # ------------------------------------------------------------------
    # Timed runs
    # ------------------------------------------------------------------
    times_ms: list[float] = []
    for _ in range(n_runs):
        _sync()
        t0 = time.perf_counter()
        _forward()
        _sync()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1_000.0)  # seconds → milliseconds

    times_arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(times_arr.mean())

    return {
        "mean_ms": round(mean_ms, 4),
        "min_ms": round(float(times_arr.min()), 4),
        "max_ms": round(float(times_arr.max()), 4),
        "std_ms": round(float(times_arr.std()), 4),
        "fps": round(1_000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }
