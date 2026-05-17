import io
import base64
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper, TensorProto

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


_ACTIVATION_OPS = {"Relu", "Sigmoid", "Tanh", "Softmax", "LogSoftmax",
                    "LeakyRelu", "Elu", "Gelu", "Selu", "HardSigmoid",
                    "HardSwish", "Mish", "Swish"}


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


class ONNXLoader(BaseLoader):
    def __init__(self):
        self.model: Optional[onnx.ModelProto] = None
        self.session: Optional[ort.InferenceSession] = None
        self.path: str = ""
        self.model_name: str = ""
        self._inference_arrays: Dict[str, "np.ndarray"] = {}

    def load(self, path: str) -> onnx.ModelProto:
        self.path = path
        self.model_name = Path(path).stem
        self.model = onnx.load(path)
        onnx.checker.check_model(self.model)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return self.model

    def build_graph(self) -> ModelGraph:
        assert self.model is not None

        graph = self.model.graph

        # Build value_info map: name → shape
        shape_map: Dict[str, List[int]] = {}
        for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
            t = vi.type.tensor_type
            if t.HasField("shape"):
                shape_map[vi.name] = [
                    d.dim_value if d.dim_value > 0 else -1
                    for d in t.shape.dim
                ]

        # Build output→node map for edges
        output_to_node: Dict[str, int] = {}

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []

        for idx, node in enumerate(graph.node):
            op = node.op_type
            node_id = f"node_{idx}"

            in_shapes = [shape_map[i] for i in node.input if i in shape_map]
            out_shapes = [shape_map[o] for o in node.output if o in shape_map]

            # Attributes
            details: Dict[str, Any] = {}
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.INT:
                    details[attr.name] = attr.i
                elif attr.type == onnx.AttributeProto.FLOAT:
                    details[attr.name] = round(attr.f, 6)
                elif attr.type == onnx.AttributeProto.INTS:
                    details[attr.name] = list(attr.ints)
                elif attr.type == onnx.AttributeProto.FLOATS:
                    details[attr.name] = list(attr.floats)
                elif attr.type == onnx.AttributeProto.STRING:
                    details[attr.name] = attr.s.decode()

            activation = op if op in _ACTIVATION_OPS else None
            name = node.name or f"{op}_{idx}"

            nodes.append(LayerNode(
                id=node_id,
                name=name,
                layer_type=op,
                category=layer_category(op),
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                total_params=0,
                trainable_params=0,
                activation=activation,
                details=details,
            ))

            for out_name in node.output:
                output_to_node[out_name] = idx

        # Wire edges: for each node, find which previous node produced its inputs
        for idx, node in enumerate(graph.node):
            for inp_name in node.input:
                if inp_name in output_to_node:
                    src_idx = output_to_node[inp_name]
                    if src_idx != idx:
                        edge = (f"node_{src_idx}", f"node_{idx}")
                        if edge not in edges:
                            edges.append(edge)

        # Count initializer params
        total_params = sum(
            int(np.prod(list(init.dims)))
            for init in graph.initializer
        )

        # Input/output shapes
        in_shape = shape_map.get(graph.input[0].name, []) if graph.input else []
        out_shape = shape_map.get(graph.output[0].name, []) if graph.output else []

        file_size_mb = os.path.getsize(self.path) / (1024 * 1024)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="ONNX",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=0,
            model_size_mb=round(file_size_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype=self._detect_weight_dtype(),
        )

    def _detect_weight_dtype(self) -> str:
        _ONNX_DTYPE = {
            1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16",
            6: "int32",   7: "int64", 10: "float16", 11: "float64", 16: "bfloat16",
        }
        counts: Dict[str, int] = {}
        for init in self.model.graph.initializer:
            dtype_name = _ONNX_DTYPE.get(init.data_type, f"type_{init.data_type}")
            size = int(np.prod(list(init.dims))) if init.dims else 1
            counts[dtype_name] = counts.get(dtype_name, 0) + size
        if not counts:
            # Fall back to input tensor type
            if self.model.graph.input:
                t = self.model.graph.input[0].type.tensor_type.elem_type
                return _ONNX_DTYPE.get(t, "unknown")
            return "unknown"
        return max(counts, key=counts.__getitem__)

    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        assert self.model is not None and self.session is not None
        self._inference_arrays = {}

        # Get input details
        inp = self.session.get_inputs()[0]
        inp_name = inp.name
        shape = inp.shape  # e.g. [1, 3, 640, 640] or [batch, H, W, C]

        tensor = _preprocess_for_onnx(image, shape)

        # Create a session that outputs all intermediate values
        all_outputs = self._get_all_outputs()
        try:
            int_session = ort.InferenceSession(
                self.path,
                providers=["CPUExecutionProvider"],
            )
            # Add all intermediate outputs
            for name in all_outputs:
                int_session._sess.add_output(name)  # type: ignore
        except Exception:
            int_session = self.session

        try:
            outputs = int_session.run(None, {inp_name: tensor})
        except Exception as e:
            return {}

        output_names = [o.name for o in int_session.get_outputs()]

        # Match outputs to graph nodes
        result: Dict[str, Any] = {}
        graph_nodes = list(self.model.graph.node)

        node_output_to_idx: Dict[str, int] = {}
        for i, node in enumerate(graph_nodes):
            for out in node.output:
                node_output_to_idx[out] = i

        for out_name, out_val in zip(output_names, outputs):
            if not isinstance(out_val, np.ndarray):
                continue
            if out_name in node_output_to_idx:
                node_idx = node_output_to_idx[out_name]
                node_id = f"node_{node_idx}"
                self._inference_arrays[node_id] = out_val
                result[node_id] = _np_stats_only(out_val)

        return result

    def _get_all_outputs(self) -> List[str]:
        names = []
        for node in self.model.graph.node:
            for out in node.output:
                if out:
                    names.append(out)
        return names

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        if layer_id not in self._inference_arrays:
            raise KeyError(layer_id)
        return _encode_np_feature_map(self._inference_arrays[layer_id])


def _preprocess_for_onnx(image: np.ndarray, shape) -> np.ndarray:
    from PIL import Image

    # Determine H, W, C from shape
    h, w = 224, 224
    channels = 3
    for dim in shape:
        if isinstance(dim, int) and dim > 0:
            if dim in (1, 3, 4):
                channels = dim
            elif dim > 4:
                if h == 224:
                    h = dim
                else:
                    w = dim

    img = Image.fromarray(image).convert("RGB").resize((w, h))
    arr = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std

    # Check if NCHW or NHWC
    if len(shape) == 4 and isinstance(shape[1], int) and shape[1] in (1, 3, 4):
        arr = arr.transpose(2, 0, 1)  # HWC → CHW
        arr = arr[np.newaxis, ...]  # [1, C, H, W]
    else:
        arr = arr[np.newaxis, ...]  # [1, H, W, C]

    return arr.astype(np.float32)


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
        fm = arr[0]  # [C, H, W] or [H, W, C]
        # Assume [C, H, W] if first dim is small
        if fm.shape[0] <= 512 and fm.shape[0] < fm.shape[-1]:
            for c in range(min(fm.shape[0], 16)):
                maps.append(_b64_from_array(fm[c]))
        else:
            for c in range(min(fm.shape[-1], 16)):
                maps.append(_b64_from_array(fm[..., c]))
    elif arr.ndim == 2:
        maps.append(_b64_from_array(arr))

    return {"maps": maps, "shape": shape, "stats": stats}
