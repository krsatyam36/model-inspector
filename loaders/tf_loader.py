import io
import base64
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


def _b64_from_array(arr: np.ndarray) -> str:
    from PIL import Image
    arr = arr.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    arr = (arr - mn) / (mx - mn + 1e-8)
    arr = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TensorFlowLoader(BaseLoader):
    def __init__(self):
        self.model = None
        self.path: str = ""
        self.model_name: str = ""
        self._tf = None
        self._inference_arrays: Dict[str, "np.ndarray"] = {}

    def _import_tf(self):
        if self._tf is None:
            import tensorflow as tf
            self._tf = tf
        return self._tf

    def load(self, path: str) -> Any:
        tf = self._import_tf()
        self.path = path
        self.model_name = Path(path).stem

        p = Path(path)
        if p.suffix in (".h5", ".keras"):
            self.model = tf.keras.models.load_model(path, compile=False)
        elif p.is_dir():
            # SavedModel directory
            self.model = tf.saved_model.load(path)
            # Try to get Keras model
            try:
                self.model = tf.keras.models.load_model(path, compile=False)
            except Exception:
                pass
        elif p.suffix == ".pb":
            # Frozen graph — wrap in a callable via tf.function
            raise ValueError(
                ".pb frozen graphs require TF1. "
                "Please export to SavedModel or Keras format."
            )
        else:
            raise ValueError(f"Unsupported TensorFlow format: {p.suffix}")

        return self.model

    def build_graph(self) -> ModelGraph:
        tf = self._import_tf()
        assert self.model is not None

        if not hasattr(self.model, "layers"):
            raise ValueError("Model does not have a `.layers` attribute. "
                             "Only Keras models are supported for graph extraction.")

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        name_to_id: Dict[str, str] = {}

        for idx, layer in enumerate(self.model.layers):
            type_name = type(layer).__name__
            cat = layer_category(type_name)
            node_id = f"layer_{idx}"
            name_to_id[layer.name] = node_id

            # Shapes
            in_shapes = []
            out_shapes = []
            try:
                if hasattr(layer, "input_shape"):
                    s = layer.input_shape
                    in_shapes = [list(s)] if isinstance(s[0], int) else [list(x) for x in s]
                if hasattr(layer, "output_shape"):
                    s = layer.output_shape
                    out_shapes = [list(s)] if isinstance(s[0], int) else [list(x) for x in s]
            except Exception:
                pass

            # Params
            tp = layer.count_params()
            tr = int(sum(tf.size(w).numpy() for w in layer.trainable_weights))

            # Activation
            activation = None
            cfg = {}
            try:
                cfg = layer.get_config()
                if "activation" in cfg:
                    act = cfg["activation"]
                    if isinstance(act, dict):
                        activation = act.get("class_name")
                    elif isinstance(act, str):
                        activation = act
            except Exception:
                pass

            # Details
            details: Dict[str, Any] = {}
            for key in ["kernel_size", "strides", "padding", "filters",
                         "units", "rate", "pool_size", "axis", "epsilon"]:
                if key in cfg:
                    details[key] = cfg[key]

            nodes.append(LayerNode(
                id=node_id,
                name=layer.name,
                layer_type=type_name,
                category=cat,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                total_params=tp,
                trainable_params=tr,
                activation=activation,
                details=details,
            ))

        # Edges from inbound nodes
        for idx, layer in enumerate(self.model.layers):
            node_id = f"layer_{idx}"
            try:
                for inbound in layer._inbound_nodes:
                    for inbound_layer in inbound.inbound_layers:
                        src_name = (inbound_layer.name
                                    if hasattr(inbound_layer, "name")
                                    else None)
                        if src_name and src_name in name_to_id:
                            edge = (name_to_id[src_name], node_id)
                            if edge not in edges:
                                edges.append(edge)
            except Exception:
                # Fall back to sequential edges
                if idx > 0:
                    edges.append((f"layer_{idx-1}", node_id))

        total_params = self.model.count_params()
        trainable_params = int(
            sum(tf.size(w).numpy() for w in self.model.trainable_weights)
        )

        in_shape = []
        out_shape = []
        try:
            in_shape = list(self.model.input_shape[1:])
            out_shape = list(self.model.output_shape[1:])
        except Exception:
            pass

        file_size_mb = os.path.getsize(self.path) / (1024 * 1024) if os.path.isfile(self.path) else 0.0

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="TensorFlow/Keras",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=trainable_params,
            model_size_mb=round(file_size_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype=self._detect_weight_dtype(),
        )

    def _detect_weight_dtype(self) -> str:
        if not hasattr(self.model, "weights"):
            return "unknown"
        counts: dict = {}
        for w in self.model.weights:
            dtype_name = w.dtype.name if hasattr(w.dtype, "name") else str(w.dtype)
            # Normalise TF dtype names to match PyTorch/ONNX convention
            dtype_name = dtype_name.replace("float", "float").replace("half", "float16")
            counts[dtype_name] = counts.get(dtype_name, 0) + int(w.shape.num_elements() or 0)
        if not counts:
            return "unknown"
        return max(counts, key=counts.__getitem__)

    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        tf = self._import_tf()
        assert self.model is not None

        if not hasattr(self.model, "layers"):
            return {}

        # Get input shape
        try:
            in_shape = self.model.input_shape  # (None, H, W, C)
            h = in_shape[1] or 224
            w = in_shape[2] or 224
        except Exception:
            h, w = 224, 224

        from PIL import Image
        img = Image.fromarray(image).convert("RGB").resize((w, h))
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr[np.newaxis, ...]  # [1, H, W, C]

        # Build intermediate model for each layer
        result: Dict[str, Any] = {}

        try:
            # Create a multi-output model capturing every layer
            outputs = [layer.output for layer in self.model.layers
                       if hasattr(layer, "output")]
            intermediate_model = tf.keras.Model(
                inputs=self.model.input, outputs=outputs
            )
            all_outputs = intermediate_model.predict(arr, verbose=0)
        except Exception:
            return {}

        self._inference_arrays = {}
        for idx, (layer, out_val) in enumerate(zip(self.model.layers, all_outputs)):
            node_id = f"layer_{idx}"
            if isinstance(out_val, np.ndarray):
                self._inference_arrays[node_id] = out_val
                result[node_id] = _np_stats_only(out_val)

        return result

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        if layer_id not in self._inference_arrays:
            raise KeyError(layer_id)
        return _encode_np_feature_map(self._inference_arrays[layer_id])


def _np_stats_only(arr: "np.ndarray") -> Dict:
    return {
        "shape": list(arr.shape),
        "stats": {
            "min":  round(float(arr.min()),  4),
            "max":  round(float(arr.max()),  4),
            "mean": round(float(arr.mean()), 4),
            "std":  round(float(arr.std()),  4),
        },
    }


def _encode_np_feature_map(arr: np.ndarray) -> Dict:
    shape = list(arr.shape)
    stats = {
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
    }
    maps = []
    if arr.ndim == 4:
        fm = arr[0]  # [H, W, C] for Keras
        for c in range(min(fm.shape[-1], 16)):
            maps.append(_b64_from_array(fm[..., c]))
    elif arr.ndim == 2:
        maps.append(_b64_from_array(arr))
    return {"maps": maps, "shape": shape, "stats": stats}
