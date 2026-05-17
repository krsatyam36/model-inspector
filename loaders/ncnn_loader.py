"""
NCNN loader — parses Tencent NCNN .param (+ optional .bin) model files.

The .param format is human-readable text, so no NCNN Python bindings are
required for graph inspection.  The .bin weight file is only needed for
inference, which is not yet supported here.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# NCNN layer type → canonical name
# ---------------------------------------------------------------------------
_NCNN_TYPE_MAP = {
    "Input":                 "Input",
    "Convolution":           "Conv2d",
    "ConvolutionDepthWise":  "DepthwiseConv2d",
    "Deconvolution":         "ConvTranspose2d",
    "DeconvolutionDepthWise":"ConvTranspose2d",
    "InnerProduct":          "Linear",
    "BatchNorm":             "BatchNorm2d",
    "InstanceNorm":          "InstanceNorm",
    "GroupNorm":             "GroupNorm",
    "LayerNorm":             "LayerNorm",
    "ReLU":                  "ReLU",
    "PReLU":                 "PReLU",
    "Sigmoid":               "Sigmoid",
    "HardSigmoid":           "HardSigmoid",
    "HardSwish":             "Hardswish",
    "GELU":                  "GELU",
    "Swish":                 "SiLU",
    "Tanh":                  "Tanh",
    "ELU":                   "ELU",
    "Mish":                  "Mish",
    "Softmax":               "Softmax",
    "Pooling":               "Pool",
    "Pooling1D":             "Pool",
    "Pooling3D":             "Pool",
    "AdaptiveAvgPool":       "AdaptiveAvgPool2d",
    "Interp":                "Upsample",
    "Concat":                "Concat",
    "Eltwise":               "Add",
    "Split":                 "Split",
    "Reshape":               "Reshape",
    "Flatten":               "Flatten",
    "Squeeze":               "Squeeze",
    "ExpandDims":            "ExpandDims",
    "Permute":               "Permute",
    "Padding":               "Pad",
    "Dropout":               "Dropout",
    "Embedding":             "Embedding",
    "LSTM":                  "LSTM",
    "GRU":                   "GRU",
    "RNN":                   "RNN",
    "MultiHeadAttention":    "Attention",
    "Attention":             "Attention",
    "YoloDetectionOutput":   "YOLODetect",
    "Yolov3DetectionOutput": "YOLODetect",
    "DetectionOutput":       "DetectionOutput",
    "NormalizeBBox":         "Normalize",
    "Normalize":             "Norm",
    "Scale":                 "Scale",
    "BinaryOp":              "BinaryOp",
    "UnaryOp":               "UnaryOp",
    "Crop":                  "Crop",
    "ShuffleChannel":        "ShuffleChannel",
    "PixelShuffle":          "PixelShuffle",
    "MatMul":                "Linear",
    "Gemm":                  "Linear",
}

# NCNN param key ids for Convolution layer
_CONV_PARAM_MAP = {
    0: "out_channels", 1: "kernel_w", 2: "dilation_w",
    3: "stride_w", 4: "pad_left", 5: "bias_term",
    6: "weight_data_size", 7: "group", 8: "int8_scale_term",
    9: "activation_type", 11: "kernel_h", 12: "dilation_h", 13: "stride_h",
}

# NCNN param key ids for InnerProduct
_FC_PARAM_MAP = {0: "out_features", 1: "bias_term", 2: "weight_data_size"}


def _parse_param_value(v: str):
    """Parse a single NCNN parameter value (int, float, or array prefix)."""
    v = v.strip()
    if v.startswith("-23330"):
        # Array inline: -23330,len,v0,v1,...
        return None  # skip arrays for now
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _parse_ncnn_param(path: str) -> Tuple[List[Dict], List[Tuple[str, str]]]:
    """
    Parse a .param file and return (layers, edges).

    Each layer dict has:
      type, name, bottoms (input blobs), tops (output blobs), params (key→val)
    """
    layers: List[Dict] = []
    blob_to_layer: Dict[str, int] = {}   # blob name → layer index that produced it
    edges: List[Tuple[str, str]] = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip() for ln in f.readlines()]

    if not lines:
        return [], []

    # First line: magic number
    magic = lines[0].strip()
    if magic not in ("7767517", "7767516"):
        raise ValueError(f"Not a valid NCNN .param file (magic={magic!r})")

    # Second line: operator_count blob_count
    if len(lines) < 2:
        return [], []
    counts = lines[1].split()
    operator_count = int(counts[0]) if counts else 0

    for line in lines[2:]:
        parts = line.split()
        if not parts:
            continue

        layer_type = parts[0]
        layer_name = parts[1] if len(parts) > 1 else layer_type
        bottom_count = int(parts[2]) if len(parts) > 2 else 0
        top_count = int(parts[3]) if len(parts) > 3 else 0

        offset = 4
        bottoms = parts[offset: offset + bottom_count]
        offset += bottom_count
        tops = parts[offset: offset + top_count]
        offset += top_count

        # Remaining: key=value pairs (0=val 1=val ...)
        params: Dict[str, Any] = {}
        for kv in parts[offset:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                params[k] = _parse_param_value(v)

        layer_idx = len(layers)
        layers.append({
            "type": layer_type,
            "name": layer_name,
            "bottoms": bottoms,
            "tops": tops,
            "params": params,
        })

        for top in tops:
            blob_to_layer[top] = layer_idx

    # Build edges
    seen: set = set()
    for tgt_idx, layer in enumerate(layers):
        for bot in layer["bottoms"]:
            if bot in blob_to_layer:
                src_idx = blob_to_layer[bot]
                if src_idx != tgt_idx:
                    e = (f"layer_{src_idx}", f"layer_{tgt_idx}")
                    if e not in seen:
                        seen.add(e)
                        edges.append(e)

    return layers, edges


class NCNNLoader(BaseLoader):
    """Parses NCNN .param model files without NCNN Python bindings."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._param_path: str = ""
        self._bin_path: Optional[str] = None
        self._raw_layers: List[Dict] = []
        self._raw_edges: List[Tuple[str, str]] = []

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        p = Path(path)
        self.model_name = p.stem

        if p.suffix.lower() == ".param":
            self._param_path = str(p)
        else:
            # Accept .bin file — look for matching .param
            param_path = p.with_suffix(".param")
            if param_path.exists():
                self._param_path = str(param_path)
            else:
                raise FileNotFoundError(
                    f"Cannot find .param file for: {path}"
                )

        self.path = self._param_path

        # Companion weights
        bin_path = Path(self._param_path).with_suffix(".bin")
        if bin_path.exists():
            self._bin_path = str(bin_path)

        self._raw_layers, self._raw_edges = _parse_ncnn_param(self._param_path)

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        nodes: List[LayerNode] = []
        total_params = 0

        for idx, raw in enumerate(self._raw_layers):
            raw_type = raw["type"]
            layer_type = _NCNN_TYPE_MAP.get(raw_type, raw_type)
            cat = layer_category(layer_type)
            node_id = f"layer_{idx}"
            p = raw["params"]

            # Estimate params for weighted layers
            params = 0
            if raw_type in ("Convolution", "ConvolutionDepthWise", "Deconvolution"):
                params = int(p.get("6") or p.get("weight_data_size") or 0)
            elif raw_type == "InnerProduct":
                params = int(p.get("2") or p.get("weight_data_size") or 0)
            total_params += params

            details: Dict[str, Any] = {}
            if raw_type in ("Convolution", "ConvolutionDepthWise"):
                kw = int(p.get("1") or 1)
                kh = int(p.get("11") or kw)
                oc = int(p.get("0") or 0)
                details = {
                    "out_channels": oc,
                    "kernel_size": [kh, kw],
                    "stride": [int(p.get("3") or 1), int(p.get("13") or 1)],
                    "padding": int(p.get("4") or 0),
                    "group": int(p.get("7") or 1),
                }

            nodes.append(LayerNode(
                id=node_id,
                name=raw["name"],
                layer_type=layer_type,
                category=cat,
                input_shapes=[],    # NCNN .param doesn't carry shapes
                output_shapes=[],
                total_params=params,
                trainable_params=params,
                activation=layer_type if cat == "activation" else None,
                details=details,
            ))

        file_mb = os.path.getsize(self._param_path) / (1024 ** 2)
        if self._bin_path:
            file_mb += os.path.getsize(self._bin_path) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=self._raw_edges,
            framework="NCNN",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=[],
            output_shape=[],
            weight_dtype="float32",
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError(
            "NCNN inference requires the ncnn Python bindings. "
            "Install them with: pip install ncnn"
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for NCNN format.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
