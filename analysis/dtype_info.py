"""
Weight / compute precision analysis.

Returns:
  - dominant_dtype      : most common weight dtype (float32, float16, int8, …)
  - is_quantized        : True if any weights are int8 / uint8 / int4
  - has_mixed_precision : True if more than one dtype is found
  - dtype_breakdown     : {dtype: element_count, …}
  - dtype_pct           : {dtype: percentage, …}
  - bytes_per_param     : estimated bytes per parameter
  - effective_size_mb   : size estimate based on actual dtypes (vs all-fp32)
  - training_precision  : human label  fp32 / fp16 / bf16 / int8 / mixed / unknown
  - layers              : {layer_id: {weight_dtype, bias_dtype}, …}  (PyTorch only)
"""

from __future__ import annotations

from typing import Any, Dict


_DTYPE_BYTES = {
    "float64":  8,
    "float32":  4,
    "bfloat16": 2,
    "float16":  2,
    "int32":    4,
    "int16":    2,
    "int8":     1,
    "uint8":    1,
    "int4":     0.5,
    "uint4":    0.5,
}

_QUANTIZED_DTYPES = {"int8", "uint8", "int4", "uint4", "int16", "uint16"}


def compute_dtype_info(loader: Any) -> Dict[str, Any]:
    """
    Analyse weight precision for any loader type.
    Falls back gracefully for ONNX and TensorFlow loaders.
    """
    framework = _detect_framework(loader)

    if framework == "pytorch":
        return _dtype_pytorch(loader)
    if framework == "onnx":
        return _dtype_onnx(loader)
    if framework == "tensorflow":
        return _dtype_tf(loader)

    return {"error": "Unsupported loader type", "dominant_dtype": "unknown"}


# ── Framework detection ──────────────────────────────────────────────

def _detect_framework(loader: Any) -> str:
    cls = type(loader).__name__.lower()
    if "pytorch" in cls:
        return "pytorch"
    if "onnx" in cls:
        return "onnx"
    if "tensorflow" in cls or "tf" in cls:
        return "tensorflow"
    # Fallback: check for model attribute types
    if hasattr(loader, "model"):
        try:
            import torch.nn as nn
            if isinstance(loader.model, nn.Module):
                return "pytorch"
        except ImportError:
            pass
    return "unknown"


# ── PyTorch ──────────────────────────────────────────────────────────

def _dtype_pytorch(loader: Any) -> Dict[str, Any]:
    import torch

    _DTYPE_NAMES = {
        torch.float32:  "float32",
        torch.float16:  "float16",
        torch.bfloat16: "bfloat16",
        torch.float64:  "float64",
        torch.int8:     "int8",
        torch.uint8:    "uint8",
        torch.int32:    "int32",
        torch.int16:    "int16",
    }

    counts: Dict[str, int] = {}
    for p in loader.model.parameters():
        name = _DTYPE_NAMES.get(p.dtype, str(p.dtype).replace("torch.", ""))
        counts[name] = counts.get(name, 0) + p.numel()

    # Per-layer detail (weight + bias)
    layer_dtypes: Dict[str, Any] = {}
    for idx, name in enumerate(loader._layer_order):
        module = loader._layer_map[name]
        entry: Dict[str, str] = {}
        if hasattr(module, "weight") and module.weight is not None:
            entry["weight_dtype"] = _DTYPE_NAMES.get(module.weight.dtype,
                                                      str(module.weight.dtype).replace("torch.", ""))
        if hasattr(module, "bias") and module.bias is not None:
            entry["bias_dtype"] = _DTYPE_NAMES.get(module.bias.dtype,
                                                    str(module.bias.dtype).replace("torch.", ""))
        if entry:
            layer_dtypes[f"layer_{idx}"] = entry

    return _build_result(counts, layer_dtypes)


# ── ONNX ─────────────────────────────────────────────────────────────

def _dtype_onnx(loader: Any) -> Dict[str, Any]:
    import numpy as np

    _ONNX_DTYPE = {
        1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16",
        6: "int32",   7: "int64", 10: "float16", 11: "float64", 16: "bfloat16",
    }

    counts: Dict[str, int] = {}
    for init in loader.model.graph.initializer:
        dtype_name = _ONNX_DTYPE.get(init.data_type, f"type_{init.data_type}")
        size = int(np.prod(list(init.dims))) if init.dims else 1
        counts[dtype_name] = counts.get(dtype_name, 0) + size

    # Also capture input tensor dtype
    input_dtype = "unknown"
    if loader.model.graph.input:
        t = loader.model.graph.input[0].type.tensor_type.elem_type
        input_dtype = _ONNX_DTYPE.get(t, f"type_{t}")

    result = _build_result(counts, {})
    result["input_dtype"] = input_dtype
    return result


# ── TensorFlow ───────────────────────────────────────────────────────

def _dtype_tf(loader: Any) -> Dict[str, Any]:
    if not hasattr(loader.model, "weights"):
        return {"error": "Model has no .weights attribute", "dominant_dtype": "unknown"}

    counts: Dict[str, int] = {}
    layer_dtypes: Dict[str, Any] = {}

    for idx, layer in enumerate(loader.model.layers):
        for w in layer.weights:
            dtype_name = w.dtype.name if hasattr(w.dtype, "name") else str(w.dtype)
            size = int(w.shape.num_elements() or 0)
            counts[dtype_name] = counts.get(dtype_name, 0) + size

        weights_for_layer = layer.weights
        if weights_for_layer:
            layer_dtypes[f"layer_{idx}"] = {
                "weight_dtype": (weights_for_layer[0].dtype.name
                                 if hasattr(weights_for_layer[0].dtype, "name")
                                 else str(weights_for_layer[0].dtype))
            }

    return _build_result(counts, layer_dtypes)


# ── Shared result builder ────────────────────────────────────────────

def _build_result(counts: Dict[str, int], layer_dtypes: Dict[str, Any]) -> Dict[str, Any]:
    if not counts:
        return {
            "dominant_dtype": "unknown",
            "is_quantized": False,
            "has_mixed_precision": False,
            "dtype_breakdown": {},
            "dtype_pct": {},
            "bytes_per_param": 4,
            "effective_size_mb": 0,
            "training_precision": "unknown",
            "layers": layer_dtypes,
        }

    total_elements = sum(counts.values())
    dominant = max(counts, key=counts.__getitem__)
    is_quantized = any(d in _QUANTIZED_DTYPES for d in counts)
    has_mixed = len(counts) > 1

    dtype_pct = {
        d: round(n / total_elements * 100, 1)
        for d, n in counts.items()
    }

    # Effective memory estimate
    effective_bytes = sum(
        n * _DTYPE_BYTES.get(d, 4) for d, n in counts.items()
    )
    effective_size_mb = round(effective_bytes / (1024 ** 2), 3)

    # Average bytes per param (for memory planning)
    bytes_per_param = round(effective_bytes / max(total_elements, 1), 2)

    # Training precision label
    if is_quantized and not has_mixed:
        training_precision = dominant  # e.g. "int8"
    elif dominant == "float16":
        training_precision = "fp16"
    elif dominant == "bfloat16":
        training_precision = "bf16"
    elif dominant == "float32":
        training_precision = "fp32"
    elif dominant == "float64":
        training_precision = "fp64"
    elif has_mixed and is_quantized:
        training_precision = "mixed (quantized)"
    elif has_mixed:
        training_precision = "mixed"
    else:
        training_precision = dominant

    # Quantization recommendation
    quantization_note = ""
    if dominant == "float32" and not is_quantized:
        quantization_note = (
            "Model uses float32. INT8 quantization could reduce size by ~4× "
            "and speed up inference 2-4× on compatible hardware."
        )
    elif dominant in ("float16", "bfloat16"):
        quantization_note = (
            f"Model uses {dominant}. Already at half-precision — "
            "suitable for GPU inference. Further INT8 quantization possible."
        )
    elif is_quantized:
        quantization_note = "Model is already quantized."

    return {
        "dominant_dtype": dominant,
        "is_quantized": is_quantized,
        "has_mixed_precision": has_mixed,
        "dtype_breakdown": counts,
        "dtype_pct": dtype_pct,
        "bytes_per_param": bytes_per_param,
        "effective_size_mb": effective_size_mb,
        "training_precision": training_precision,
        "quantization_note": quantization_note,
        "layers": layer_dtypes,
    }
