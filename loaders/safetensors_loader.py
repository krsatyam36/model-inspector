"""
SafeTensors loader — inspects HuggingFace .safetensors weight files.

SafeTensors is a weights-only format (no computation graph).  The header is a
simple JSON block, so basic inspection works without the safetensors library.
When the library IS available, individual tensors can be loaded for weight stats.
"""

import json
import os
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category

# dtype tag → (normalised name, bytes-per-element)
_SF_DTYPE = {
    "F64":  ("float64",  8),
    "F32":  ("float32",  4),
    "BF16": ("bfloat16", 2),
    "F16":  ("float16",  2),
    "I64":  ("int64",    8),
    "I32":  ("int32",    4),
    "I16":  ("int16",    2),
    "I8":   ("int8",     1),
    "U8":   ("uint8",    1),
    "BOOL": ("bool",     1),
}

_NP_DTYPE = {
    "float32": np.float32, "float16": np.float16,
    "float64": np.float64, "int8": np.int8, "int16": np.int16,
    "int32": np.int32, "int64": np.int64, "uint8": np.uint8,
    "bool": np.bool_,
}


def _read_header(path: str) -> Dict[str, Any]:
    """Parse SafeTensors file header (pure-Python, no extra library needed)."""
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError("File too small to be a valid SafeTensors file.")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_raw = f.read(header_len)
    return json.loads(header_raw)


def _infer_type(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["conv"]):
        return "Conv"
    if any(k in n for k in ["bn", "batchnorm", "batch_norm", "layernorm",
                              "layer_norm", "ln_", ".ln", "norm"]):
        return "Norm"
    if any(k in n for k in ["attn", "attention", "self_attn", "cross_attn",
                              "q_proj", "k_proj", "v_proj", "o_proj", "c_attn"]):
        return "Attention"
    if any(k in n for k in ["mlp", "ffn", "feed_forward",
                              "gate_proj", "up_proj", "down_proj",
                              "c_fc", "c_proj"]):
        return "MLP"
    if any(k in n for k in ["embed", "embedding", "token", "wte", "wpe"]):
        return "Embedding"
    if any(k in n for k in ["linear", "fc", "dense", "proj", "head",
                              "classifier", "lm_head", "output_proj"]):
        return "Linear"
    return "Tensor"


class SafeTensorsLoader(BaseLoader):
    """Loads .safetensors weight files without requiring the safetensors library."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._header: Dict[str, Any] = {}      # raw JSON header
        self._tensor_meta: Dict[str, Any] = {} # name → {dtype, shape, offsets}
        self._data_offset: int = 0             # byte offset where tensor data begins

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        self.model_name = Path(path).stem
        header = _read_header(path)
        magic = header.pop("__metadata__", {})  # user-defined metadata, keep separate
        self._header = header
        self._tensor_meta = {
            k: v for k, v in header.items()
            if isinstance(v, dict) and "dtype" in v
        }
        # data starts after 8 (length prefix) + header bytes
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
        self._data_offset = 8 + hlen

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        meta = self._tensor_meta

        # Group tensors by "layer prefix" (remove terminal .weight / .bias / etc.)
        groups: Dict[str, List[Tuple[str, Dict]]] = defaultdict(list)
        for name, info in meta.items():
            parts = name.split(".")
            group = ".".join(parts[:-1]) if len(parts) > 1 else name
            groups[group].append((name, info))

        sorted_groups = sorted(groups.items())

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0
        dtype_counts: Dict[str, int] = {}

        for idx, (group_name, tensors) in enumerate(sorted_groups):
            node_id = f"layer_{idx}"
            group_params = 0
            out_shapes = []

            for tensor_name, info in tensors:
                shape = info.get("shape", [])
                dtype_tag = info.get("dtype", "F32")
                n_elems = int(np.prod(shape)) if shape else 0
                group_params += n_elems
                out_shapes.append(shape)
                norm_dtype, _ = _SF_DTYPE.get(dtype_tag, (dtype_tag.lower(), 4))
                dtype_counts[norm_dtype] = dtype_counts.get(norm_dtype, 0) + n_elems

            total_params += group_params
            layer_type = _infer_type(group_name)
            cat = layer_category(layer_type)
            leaf_names = [t[0].split(".")[-1] for t in tensors]

            nodes.append(LayerNode(
                id=node_id,
                name=group_name,
                layer_type=layer_type,
                category=cat,
                input_shapes=[],
                output_shapes=out_shapes,
                total_params=group_params,
                trainable_params=group_params,
                activation=None,
                details={"tensors": leaf_names},
            ))

            if idx > 0:
                edges.append((f"layer_{idx - 1}", node_id))

        weight_dtype = max(dtype_counts, key=dtype_counts.__getitem__) if dtype_counts else "float32"
        file_mb = os.path.getsize(self.path) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="SafeTensors",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=[],
            output_shape=[],
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    def get_weight_arrays(self) -> Dict[str, np.ndarray]:
        """Load all tensors as numpy arrays (mmap from file for efficiency)."""
        arrays: Dict[str, np.ndarray] = {}
        with open(self.path, "rb") as f:
            for name, info in self._tensor_meta.items():
                dtype_tag = info.get("dtype", "F32")
                shape = info.get("shape", [])
                offsets = info.get("data_offsets", [0, 0])
                norm_dtype, _ = _SF_DTYPE.get(dtype_tag, ("float32", 4))
                np_dtype = _NP_DTYPE.get(norm_dtype, np.float32)
                # Skip non-float (bfloat16 can't be cast to np, skip it)
                if norm_dtype == "bfloat16":
                    continue
                try:
                    f.seek(self._data_offset + offsets[0])
                    nbytes = offsets[1] - offsets[0]
                    raw = f.read(nbytes)
                    arr = np.frombuffer(raw, dtype=np_dtype)
                    if shape:
                        arr = arr.reshape(shape)
                    arrays[name] = arr
                except Exception:
                    continue
        return arrays

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError(
            "SafeTensors is a weights-only format — inference requires "
            "pairing with a model architecture definition."
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for SafeTensors format.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
