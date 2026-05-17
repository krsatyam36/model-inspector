"""
Per-layer weight statistics for a loaded PyTorch model.

For every leaf layer that exposes a .weight attribute the following are computed:
  - L1 norm         (sum of absolute values)
  - L2 norm         (Frobenius / Euclidean norm)
  - Sparsity        (fraction of weight elements whose absolute value < 1e-4)
  - Mean
  - Standard deviation
  - 30-bin histogram of raw weight values
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch


def compute_weight_stats(loader: Any) -> Dict[str, Any]:
    """
    Compute weight statistics for every weighted layer.

    Supports PyTorch, ONNX, TensorFlow, SafeTensors, and NumPy loaders.
    Returns an empty dict for formats where weights are not accessible
    (e.g. quantised GGUF, TFLite, CoreML, NCNN without a parsed .bin).
    """
    cls = type(loader).__name__
    if cls == "ONNXLoader":
        return _weight_stats_onnx(loader)
    if cls == "TensorFlowLoader":
        return _weight_stats_tf(loader)
    if cls in ("SafeTensorsLoader", "NumpyLoader"):
        return _weight_stats_numpy_archive(loader)
    # GGUFLoader, TFLiteLoader, CoreMLLoader, OpenVINOLoader, NCNNLoader,
    # PaddleLoader, SKLearnLoader — skip or return empty
    if cls in ("GGUFLoader", "TFLiteLoader", "CoreMLLoader",
               "OpenVINOLoader", "NCNNLoader", "PaddleLoader"):
        return {}
    if cls == "SKLearnLoader":
        return _weight_stats_sklearn(loader)
    # PyTorch (default)
    return _weight_stats_pytorch(loader)


def _weight_stats_pytorch(loader: Any) -> Dict[str, Any]:
    if loader.model is None:
        raise RuntimeError("Loader has no model — call loader.load() first.")

    result: Dict[str, Any] = {}

    for idx, name in enumerate(loader._layer_order):
        module = loader._layer_map[name]

        if not hasattr(module, "weight") or module.weight is None:
            continue

        layer_id = f"layer_{idx}"
        w: torch.Tensor = module.weight.detach().cpu().float()
        w_np: np.ndarray = w.numpy().ravel()   # flat view

        n_total = w_np.size
        if n_total == 0:
            continue

        # Norms
        norm_l1 = float(np.abs(w_np).sum())
        norm_l2 = float(np.sqrt((w_np ** 2).sum()))

        # Sparsity: fraction of weights with |w| < 1e-4
        sparsity = float((np.abs(w_np) < 1e-4).sum()) / n_total

        # Mean & std
        mean = float(w_np.mean())
        std = float(w_np.std())

        # 30-bin histogram
        counts, bin_edges = np.histogram(w_np, bins=30)
        histogram: Dict[str, List] = {
            "bins": [round(float(v), 6) for v in bin_edges.tolist()],
            "counts": counts.tolist(),
        }

        result[layer_id] = {
            "norm_l1": round(norm_l1, 6),
            "norm_l2": round(norm_l2, 6),
            "sparsity": round(sparsity, 6),
            "mean": round(mean, 8),
            "std": round(std, 8),
            "histogram": histogram,
        }

    return result


def _weight_stats_onnx(loader: Any) -> Dict[str, Any]:
    """Weight statistics for ONNX initializers (weights)."""
    try:
        from onnx import numpy_helper
    except ImportError:
        return {}

    # Build a map from initializer name → the first graph node that uses it
    init_to_node: Dict[str, int] = {}
    for node_idx, node in enumerate(loader.model.graph.node):
        for inp_name in node.input:
            if inp_name not in init_to_node:
                init_to_node[inp_name] = node_idx

    result: Dict[str, Any] = {}
    for i, init in enumerate(loader.model.graph.initializer):
        # Skip scalars and 1-D bias vectors
        if len(init.dims) < 2:
            continue
        try:
            w_np: np.ndarray = numpy_helper.to_array(init).ravel().astype(np.float32)
        except Exception:
            continue

        n_total = w_np.size
        if n_total == 0:
            continue

        # Use the consuming node index as key so the UI can correlate with graph nodes
        node_idx = init_to_node.get(init.name)
        layer_id = f"node_{node_idx}" if node_idx is not None else f"init_{i}"

        counts, bin_edges = np.histogram(w_np, bins=30)
        result[layer_id] = {
            "norm_l1":   round(float(np.abs(w_np).sum()), 6),
            "norm_l2":   round(float(np.sqrt((w_np ** 2).sum())), 6),
            "sparsity":  round(float((np.abs(w_np) < 1e-4).sum()) / n_total, 6),
            "mean":      round(float(w_np.mean()), 8),
            "std":       round(float(w_np.std()), 8),
            "histogram": {
                "bins":   [round(float(v), 6) for v in bin_edges.tolist()],
                "counts": counts.tolist(),
            },
        }
    return result


def _weight_stats_tf(loader: Any) -> Dict[str, Any]:
    """Weight statistics for TensorFlow/Keras layers."""
    if loader.model is None or not hasattr(loader.model, "layers"):
        return {}

    result: Dict[str, Any] = {}
    for layer_idx, layer in enumerate(loader.model.layers):
        for w in layer.weights:
            w_name = w.name if hasattr(w, "name") else str(w)
            # Skip biases (rank-1) and non-array types
            try:
                arr = w.numpy().ravel().astype(np.float32)
            except Exception:
                continue
            if arr.ndim == 0 or arr.size < 2 or "bias" in w_name.lower():
                continue

            layer_id = f"layer_{layer_idx}"
            n_total = arr.size
            counts, bin_edges = np.histogram(arr, bins=30)
            result[layer_id] = {
                "norm_l1":   round(float(np.abs(arr).sum()), 6),
                "norm_l2":   round(float(np.sqrt((arr ** 2).sum())), 6),
                "sparsity":  round(float((np.abs(arr) < 1e-4).sum()) / n_total, 6),
                "mean":      round(float(arr.mean()), 8),
                "std":       round(float(arr.std()), 8),
                "histogram": {
                    "bins":   [round(float(v), 6) for v in bin_edges.tolist()],
                    "counts": counts.tolist(),
                },
            }
            break  # one weight tensor per layer is enough for stats
    return result


def _weight_stats_numpy_archive(loader: Any) -> Dict[str, Any]:
    """Weight statistics for SafeTensors and NumPy loaders via get_weight_arrays()."""
    try:
        arrays = loader.get_weight_arrays()
    except Exception:
        return {}

    result: Dict[str, Any] = {}
    for i, (name, arr) in enumerate(arrays.items()):
        # Skip scalars, 1-D bias vectors, and explicitly named biases
        if arr.ndim < 2 or "bias" in name.lower().split("/")[-1].split(".")[-1]:
            continue
        try:
            w_np = arr.ravel().astype(np.float32)
        except Exception:
            continue
        if w_np.size < 2:
            continue

        n_total = w_np.size
        counts, bin_edges = np.histogram(w_np, bins=30)
        result[f"layer_{i}"] = {
            "norm_l1":   round(float(np.abs(w_np).sum()), 6),
            "norm_l2":   round(float(np.sqrt((w_np ** 2).sum())), 6),
            "sparsity":  round(float((np.abs(w_np) < 1e-4).sum()) / n_total, 6),
            "mean":      round(float(w_np.mean()), 8),
            "std":       round(float(w_np.std()), 8),
            "histogram": {
                "bins":   [round(float(v), 6) for v in bin_edges.tolist()],
                "counts": counts.tolist(),
            },
        }
    return result


def _weight_stats_sklearn(loader: Any) -> Dict[str, Any]:
    """Weight statistics for scikit-learn models (linear weights and MLP coefficients)."""
    model = getattr(loader, "_model", None)
    if model is None:
        return {}

    result: Dict[str, Any] = {}
    arrays: List[np.ndarray] = []

    try:
        if hasattr(model, "coefs_"):      # MLP
            arrays = model.coefs_
        elif hasattr(model, "coef_"):     # Linear models
            c = np.atleast_2d(model.coef_)
            arrays = [c]
        elif hasattr(model, "feature_importances_"):  # Tree ensembles
            arrays = [model.feature_importances_]
    except Exception:
        return {}

    for i, arr in enumerate(arrays):
        try:
            w_np = np.asarray(arr).ravel().astype(np.float32)
        except Exception:
            continue
        if w_np.size < 2:
            continue

        n_total = w_np.size
        counts, bin_edges = np.histogram(w_np, bins=30)
        result[f"layer_{i}"] = {
            "norm_l1":   round(float(np.abs(w_np).sum()), 6),
            "norm_l2":   round(float(np.sqrt((w_np ** 2).sum())), 6),
            "sparsity":  round(float((np.abs(w_np) < 1e-4).sum()) / n_total, 6),
            "mean":      round(float(w_np.mean()), 8),
            "std":       round(float(w_np.std()), 8),
            "histogram": {
                "bins":   [round(float(v), 6) for v in bin_edges.tolist()],
                "counts": counts.tolist(),
            },
        }
    return result
