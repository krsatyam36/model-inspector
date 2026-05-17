from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class LayerNode:
    id: str
    name: str
    layer_type: str          # "Conv2d", "ReLU", "Linear", etc.
    category: str            # "conv", "norm", "activation", "pool", "linear", "other"
    input_shapes: List[List[int]]
    output_shapes: List[List[int]]
    total_params: int
    trainable_params: int
    activation: Optional[str]
    details: Dict = field(default_factory=dict)  # kernel_size, stride, padding, etc.


@dataclass
class ModelGraph:
    nodes: List[LayerNode]
    edges: List[Tuple[str, str]]   # (source_id, target_id)
    framework: str
    model_name: str
    total_params: int
    trainable_params: int
    model_size_mb: float
    input_shape: List[int]
    output_shape: List[int]
    weight_dtype: str = "float32"  # dominant weight precision


class BaseLoader:
    def load(self, path: str) -> Any:
        raise NotImplementedError

    def build_graph(self) -> ModelGraph:
        raise NotImplementedError

    def run_attribution(self, image: np.ndarray) -> Dict[str, Any]:
        """Gradient-weighted importance per layer. Override in subclasses."""
        return {}

    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Returns dict keyed by layer id:
        {layer_id: {"shape": [...], "stats": {...}}}
        """
        raise NotImplementedError

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        """Return {"maps": [b64_png, ...], "shape": [...], "stats": {...}} for one layer.
        Raises KeyError if layer_id is not in the inference cache.
        """
        raise NotImplementedError

    def get_weight_connections(self, attribution_scores: dict) -> list:
        """Return top weighted connections scored by attribution.  Override in subclasses."""
        return []


def layer_category(type_name: str) -> str:
    t = type_name.lower()
    if any(k in t for k in ["conv"]):
        return "conv"
    if any(k in t for k in ["batchnorm", "layernorm", "groupnorm", "instancenorm"]):
        return "norm"
    if any(k in t for k in ["relu", "gelu", "silu", "sigmoid", "tanh", "hardswish",
                              "leakyrelu", "elu", "softmax", "activation", "mish"]):
        return "activation"
    if any(k in t for k in ["pool", "avgpool", "maxpool", "adaptiveavgpool"]):
        return "pool"
    if any(k in t for k in ["linear", "dense", "fc", "gemm"]):
        return "linear"
    if any(k in t for k in ["dropout"]):
        return "dropout"
    if any(k in t for k in ["upsample", "interpolate", "resize"]):
        return "upsample"
    if any(k in t for k in ["add", "concat", "mul", "sum"]):
        return "merge"
    return "other"
