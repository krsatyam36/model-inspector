"""
TFLite loader — inspects TensorFlow Lite .tflite flatbuffer models.

Requires tensorflow (already a project dependency) or the lightweight
tflite-runtime package.  Falls back gracefully if neither is present.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# TFLite builtin op-name → canonical layer type
# ---------------------------------------------------------------------------
_TFLITE_TYPE_MAP = {
    "CONV_2D":                "Conv2d",
    "DEPTHWISE_CONV_2D":      "DepthwiseConv2d",
    "CONV_2D_TRANSPOSE":      "ConvTranspose2d",
    "FULLY_CONNECTED":        "Linear",
    "BATCH_MATMUL":           "Linear",
    "BATCH_NORM":             "BatchNorm2d",
    "SOFTMAX":                "Softmax",
    "RELU":                   "ReLU",
    "RELU6":                  "ReLU6",
    "RELU_N1_TO_1":           "ReLU",
    "LEAKY_RELU":             "LeakyReLU",
    "HARD_SWISH":             "Hardswish",
    "GELU":                   "GELU",
    "LOGISTIC":               "Sigmoid",
    "TANH":                   "Tanh",
    "PRELU":                  "PReLU",
    "MAX_POOL_2D":            "MaxPool2d",
    "AVERAGE_POOL_2D":        "AvgPool2d",
    "L2_POOL_2D":             "Pool",
    "RESIZE_BILINEAR":        "Upsample",
    "RESIZE_NEAREST_NEIGHBOR":"Upsample",
    "CONCATENATION":          "Concat",
    "ADD":                    "Add",
    "MUL":                    "Mul",
    "SUB":                    "Sub",
    "MEAN":                   "Mean",
    "RESHAPE":                "Reshape",
    "SQUEEZE":                "Squeeze",
    "EXPAND_DIMS":            "ExpandDims",
    "TRANSPOSE":              "Transpose",
    "STRIDED_SLICE":          "Slice",
    "SPLIT":                  "Split",
    "GATHER":                 "Gather",
    "EMBEDDING_LOOKUP":       "Embedding",
    "LSTM":                   "LSTM",
    "RNN":                    "RNN",
    "UNIDIRECTIONAL_SEQUENCE_LSTM": "LSTM",
    "BIDIRECTIONAL_SEQUENCE_LSTM":  "LSTM",
    "DEQUANTIZE":             "Dequantize",
    "QUANTIZE":               "Quantize",
    "PAD":                    "Pad",
    "PADV2":                  "Pad",
    "MIRROR_PAD":             "Pad",
    "SPACE_TO_DEPTH":         "SpaceToDepth",
    "DEPTH_TO_SPACE":         "DepthToSpace",
    "FLOOR":                  "Floor",
    "CEIL":                   "Ceil",
    "ABS":                    "Abs",
    "NEG":                    "Neg",
    "EXP":                    "Exp",
    "LOG":                    "Log",
    "SQRT":                   "Sqrt",
    "ARG_MAX":                "ArgMax",
    "ARG_MIN":                "ArgMin",
    "TOPK_V2":                "TopK",
    "CAST":                   "Cast",
    "SHAPE":                  "Shape",
    "FILL":                   "Fill",
    "RANGE":                  "Range",
    "WHERE":                  "Where",
    "NON_MAX_SUPPRESSION_V4": "NMS",
    "NON_MAX_SUPPRESSION_V5": "NMS",
    "DETECTION_POSTPROCESS":  "PostProcess",
}

_TFLITE_NP_DTYPE = {
    0: "float32", 1: "float16", 2: "int32", 3: "uint8",
    4: "int64", 5: "string", 6: "bool", 7: "int16",
    8: "complex64", 9: "int8", 10: "float64", 11: "complex128",
}


def _get_interpreter():
    """Return (interpreter_class, source_description)."""
    try:
        import tensorflow as tf
        return tf.lite.Interpreter, "tensorflow"
    except ImportError:
        pass
    try:
        import tflite_runtime.interpreter as tflite
        return tflite.Interpreter, "tflite_runtime"
    except ImportError:
        pass
    raise ImportError(
        "TFLite inference requires either 'tensorflow' or 'tflite-runtime'. "
        "Install one of them to use TFLite models."
    )


class TFLiteLoader(BaseLoader):
    """Loads and inspects TensorFlow Lite .tflite flatbuffer models."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._interpreter = None
        self._tensor_map: Dict[int, Dict] = {}   # index → tensor_detail
        self._ops: List[Dict] = []               # from _get_ops_details()
        self._inference_arrays: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        self.model_name = Path(path).stem
        InterpreterClass, _ = _get_interpreter()
        self._interpreter = InterpreterClass(model_path=path)
        self._interpreter.allocate_tensors()

        tensor_details = self._interpreter.get_tensor_details()
        self._tensor_map = {t["index"]: t for t in tensor_details}

        try:
            self._ops = self._interpreter._get_ops_details()
        except AttributeError:
            self._ops = []

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        assert self._interpreter is not None

        inp_details = self._interpreter.get_input_details()
        out_details = self._interpreter.get_output_details()

        in_shape = list(inp_details[0]["shape"]) if inp_details else []
        out_shape = list(out_details[0]["shape"]) if out_details else []

        # Detect dominant dtype from input and weight tensors
        dtype_counts: Dict[str, int] = {}
        for t in self._tensor_map.values():
            dtype_id = t.get("dtype")
            if dtype_id is not None:
                d_name = _TFLITE_NP_DTYPE.get(
                    dtype_id if isinstance(dtype_id, int) else 0, str(dtype_id))
                n = int(np.prod(t.get("shape", [1])))
                dtype_counts[d_name] = dtype_counts.get(d_name, 0) + n

        # Quantisation check
        is_quantised = any(t.get("quantization", (0, 0)) != (0.0, 0)
                           for t in self._tensor_map.values())
        weight_dtype = "int8" if is_quantised else (
            max(dtype_counts, key=dtype_counts.__getitem__) if dtype_counts else "float32")

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0

        # Build output-tensor → node-id map for edges
        tensor_to_node: Dict[int, str] = {}

        for op_idx, op in enumerate(self._ops):
            op_name = op.get("op_name", "Unknown")
            layer_type = _TFLITE_TYPE_MAP.get(op_name, op_name)
            cat = layer_category(layer_type)
            node_id = f"op_{op_idx}"

            inputs = op.get("inputs", [])
            outputs = op.get("outputs", [])

            in_shapes = [
                list(self._tensor_map[i]["shape"])
                for i in inputs if i in self._tensor_map
                and len(self._tensor_map[i].get("shape", [])) > 0
            ]
            out_shapes = [
                list(self._tensor_map[o]["shape"])
                for o in outputs if o in self._tensor_map
                and len(self._tensor_map[o].get("shape", [])) > 0
            ]

            # Count params from weight tensors (index >= n_model_inputs usually)
            n_inputs = len(inp_details)
            op_params = 0
            for i in inputs:
                td = self._tensor_map.get(i, {})
                shp = td.get("shape", [])
                # Weight tensors are usually not in the graph's input/output list
                if i not in [d["index"] for d in inp_details] and len(shp) > 1:
                    op_params += int(np.prod(shp))
            total_params += op_params

            nodes.append(LayerNode(
                id=node_id,
                name=op.get("op_name", f"op_{op_idx}"),
                layer_type=layer_type,
                category=cat,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                total_params=op_params,
                trainable_params=0,
                activation=layer_type if cat == "activation" else None,
                details={},
            ))

            for out_idx in outputs:
                tensor_to_node[out_idx] = node_id

            # Wire edges
            for in_idx in inputs:
                if in_idx in tensor_to_node:
                    src_node = tensor_to_node[in_idx]
                    if src_node != node_id:
                        e = (src_node, node_id)
                        if e not in edges:
                            edges.append(e)

        # If no op details available, build placeholder from tensor list
        if not nodes:
            nodes.append(LayerNode(
                id="input_0", name="input", layer_type="Input",
                category="other", input_shapes=[], output_shapes=[in_shape],
                total_params=0, trainable_params=0, activation=None, details={},
            ))
            nodes.append(LayerNode(
                id="output_0", name="output", layer_type="Output",
                category="other", input_shapes=[in_shape], output_shapes=[out_shape],
                total_params=0, trainable_params=0, activation=None, details={},
            ))
            edges.append(("input_0", "output_0"))

        file_mb = os.path.getsize(self.path) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="TFLite",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=0,
            model_size_mb=round(file_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        assert self._interpreter is not None
        self._inference_arrays = {}

        inp_details = self._interpreter.get_input_details()
        out_details = self._interpreter.get_output_details()

        inp_shape = list(inp_details[0]["shape"])   # e.g. [1, 224, 224, 3]
        inp_dtype = inp_details[0]["dtype"]

        # Resize image to match expected spatial dims
        from PIL import Image
        h = inp_shape[1] if len(inp_shape) >= 3 else 224
        w = inp_shape[2] if len(inp_shape) >= 4 else 224
        img = Image.fromarray(image).convert("RGB").resize((w, h))
        arr = np.array(img)

        if inp_dtype == np.uint8:
            tensor = arr.astype(np.uint8)[np.newaxis]
        elif inp_dtype == np.int8:
            scale, zero_point = inp_details[0].get("quantization", (1.0, 0))
            arr_f = arr.astype(np.float32) / 255.0
            tensor = np.clip(arr_f / (scale if scale else 1.0) + zero_point,
                             -128, 127).astype(np.int8)[np.newaxis]
        else:
            arr_f = arr.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            tensor = ((arr_f - mean) / std)[np.newaxis].astype(np.float32)

        self._interpreter.set_tensor(inp_details[0]["index"], tensor)
        self._interpreter.invoke()

        result: Dict[str, Any] = {}
        for od in out_details:
            out_val = self._interpreter.get_tensor(od["index"])
            node_id = f"output_{od['index']}"
            self._inference_arrays[node_id] = out_val
            result[node_id] = {
                "shape": list(out_val.shape),
                "stats": {
                    "min":  round(float(out_val.min()),  4),
                    "max":  round(float(out_val.max()),  4),
                    "mean": round(float(out_val.mean()), 4),
                    "std":  round(float(out_val.std()),  4),
                },
            }
        return result

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        if layer_id not in self._inference_arrays:
            raise KeyError(layer_id)
        arr = self._inference_arrays[layer_id]
        return {
            "maps": [], "shape": list(arr.shape),
            "stats": {
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std()), 4),
            },
        }

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
