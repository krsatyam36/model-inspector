"""
NumPy weight loader — inspects .npy (single tensor) and .npz (named tensors) files.

Useful for inspecting raw weight archives produced by JAX, Flax, custom training
loops, or any framework that saves weights as NumPy arrays.
"""

import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


def _infer_type(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["kernel", "weight", "conv"]):
        # 4-D arrays are likely conv weights
        return "Conv" if False else "Linear"  # refined below
    if any(k in n for k in ["bias"]):
        return "Bias"
    if any(k in n for k in ["embed", "embedding", "lookup"]):
        return "Embedding"
    if any(k in n for k in ["norm", "scale", "shift", "gamma", "beta", "ln", "bn"]):
        return "Norm"
    if any(k in n for k in ["attn", "attention", "query", "key", "value"]):
        return "Attention"
    return "Tensor"


def _infer_type_from_shape(name: str, shape: List[int]) -> str:
    base = _infer_type(name)
    if base == "Linear" and len(shape) == 4:
        return "Conv2d"
    return base


class NumpyLoader(BaseLoader):
    """Loads .npy (single tensor) or .npz (multi-tensor archive) files."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._arrays: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        self.model_name = Path(path).stem
        ext = Path(path).suffix.lower()

        if ext == ".npy":
            arr = np.load(path, allow_pickle=False)
            self._arrays = {"array": arr}
        elif ext == ".npz":
            npz = np.load(path, allow_pickle=False)
            self._arrays = {k: npz[k] for k in npz.files}
        else:
            raise ValueError(f"Unsupported NumPy extension: {ext}")

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        arrays = self._arrays

        # Group by "layer prefix" (name minus last segment)
        groups: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
        for name, arr in arrays.items():
            parts = name.split("/")
            group = "/".join(parts[:-1]) if len(parts) > 1 else name
            groups[group].append((name, arr))

        sorted_groups = sorted(groups.items())

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0
        dtype_counts: Dict[str, int] = {}

        for idx, (group_name, tensors) in enumerate(sorted_groups):
            node_id = f"layer_{idx}"
            group_params = 0
            out_shapes = []

            for tname, arr in tensors:
                n = arr.size
                group_params += n
                out_shapes.append(list(arr.shape))
                d = str(arr.dtype)
                dtype_counts[d] = dtype_counts.get(d, 0) + n

            total_params += group_params

            # Use the first array's shape to infer type
            first_name, first_arr = tensors[0]
            layer_type = _infer_type_from_shape(
                first_name, list(first_arr.shape))
            cat = layer_category(layer_type)
            leaf_names = [t[0].split("/")[-1] for t in tensors]

            nodes.append(LayerNode(
                id=node_id,
                name=group_name or first_name,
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
            framework="NumPy",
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
        return {
            k: v for k, v in self._arrays.items()
            if v.ndim >= 2 and "bias" not in k.lower()
        }

    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError(
            "NumPy weight archives do not contain executable graph information. "
            "Load the architecture separately and assign these weights."
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for NumPy archives.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
