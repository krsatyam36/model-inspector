"""
OpenVINO IR loader — inspects Intel OpenVINO Intermediate Representation models.

The graph is encoded in an XML file; weights live in a companion .bin file.
Basic graph inspection is done with Python's built-in xml.etree.ElementTree —
no OpenVINO runtime required.  If openvino is installed, inference is also
available.
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# OpenVINO layer type → canonical name
# ---------------------------------------------------------------------------
_OV_TYPE_MAP = {
    "Convolution":              "Conv2d",
    "GroupConvolution":         "Conv2d",
    "ConvolutionBackpropData":  "ConvTranspose2d",
    "MatMul":                   "Linear",
    "FullyConnected":           "Linear",
    "BatchNormInference":       "BatchNorm2d",
    "GroupNormalization":       "GroupNorm",
    "NormalizeL2":              "Norm",
    "MVN":                      "Norm",
    "ReLU":                     "ReLU",
    "Relu":                     "ReLU",
    "LeakyReLU":                "LeakyReLU",
    "PReLU":                    "PReLU",
    "Sigmoid":                  "Sigmoid",
    "Tanh":                     "Tanh",
    "Softmax":                  "Softmax",
    "HSwish":                   "Hardswish",
    "HSigmoid":                 "HardSigmoid",
    "Gelu":                     "GELU",
    "Mish":                     "Mish",
    "Clamp":                    "ReLU6",
    "MaxPool":                  "MaxPool2d",
    "AvgPool":                  "AvgPool2d",
    "AdaptiveAvgPool":          "AdaptiveAvgPool2d",
    "Interpolate":              "Upsample",
    "Concat":                   "Concat",
    "Add":                      "Add",
    "Multiply":                 "Mul",
    "Subtract":                 "Sub",
    "Divide":                   "Div",
    "Squeeze":                  "Squeeze",
    "Unsqueeze":                "Unsqueeze",
    "Reshape":                  "Reshape",
    "Transpose":                "Transpose",
    "Gather":                   "Gather",
    "GatherElements":           "Gather",
    "Split":                    "Split",
    "VariadicSplit":            "Split",
    "Pad":                      "Pad",
    "Einsum":                   "Einsum",
    "LSTM":                     "LSTM",
    "LSTMSequence":             "LSTM",
    "GRUSequence":              "GRU",
    "RNNSequence":              "RNN",
    "Broadcast":                "Broadcast",
    "Tile":                     "Tile",
    "DepthToSpace":             "DepthToSpace",
    "SpaceToDepth":             "SpaceToDepth",
    "Parameter":                "Input",
    "Result":                   "Output",
    "Constant":                 "Constant",
    "Convert":                  "Cast",
    "FakeQuantize":             "Quantize",
    "Attention":                "Attention",
    "MultiHeadAttention":       "Attention",
    "ScaledDotProductAttention":"Attention",
    "EmbeddingBagOffsets":      "Embedding",
}

_ACTIVATION_OPS = {"ReLU", "LeakyReLU", "PReLU", "Sigmoid", "Tanh", "Softmax",
                   "Hardswish", "HardSigmoid", "GELU", "Mish", "ReLU6", "ELU"}


def _parse_shape(port_elem) -> List[int]:
    dims = []
    for dim in port_elem.findall("dim"):
        try:
            dims.append(int(dim.text))
        except (TypeError, ValueError):
            dims.append(-1)
    return dims


def _parse_attributes(data_elem) -> Dict[str, Any]:
    if data_elem is None:
        return {}
    return dict(data_elem.attrib)


class OpenVINOLoader(BaseLoader):
    """Parses OpenVINO IR (.xml + optional .bin) models."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._xml_path: str = ""
        self._bin_path: Optional[str] = None
        self._ov_model = None
        self._ov_compiled = None

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        """Accept either the .xml file or its directory."""
        p = Path(path)
        if p.suffix.lower() == ".xml":
            self._xml_path = str(p)
        elif p.is_dir():
            xmls = list(p.glob("*.xml"))
            if not xmls:
                raise FileNotFoundError(f"No .xml file found in directory: {path}")
            self._xml_path = str(xmls[0])
        else:
            raise ValueError(f"OpenVINO IR requires a .xml file, got: {path}")

        self.path = self._xml_path
        self.model_name = Path(self._xml_path).stem

        # Look for companion .bin
        bin_path = Path(self._xml_path).with_suffix(".bin")
        if bin_path.exists():
            self._bin_path = str(bin_path)

        # Try loading with openvino runtime for inference support
        try:
            from openvino.runtime import Core
            core = Core()
            if self._bin_path:
                self._ov_model = core.read_model(
                    model=self._xml_path, weights=self._bin_path)
            else:
                self._ov_model = core.read_model(model=self._xml_path)
        except Exception:
            self._ov_model = None  # inference unavailable, parse-only mode

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        tree = ET.parse(self._xml_path)
        root = tree.getroot()

        net_name = root.get("name", self.model_name)
        layers_elem = root.find("layers")
        edges_elem = root.find("edges")

        if layers_elem is None:
            raise ValueError("OpenVINO XML has no <layers> element")

        nodes: List[LayerNode] = []
        id_map: Dict[str, str] = {}          # xml layer-id → node_id
        total_params = 0
        dtype_counts: Dict[str, int] = {}

        for xml_layer in layers_elem:
            xml_id = xml_layer.get("id", "")
            raw_type = xml_layer.get("type", "Unknown")
            layer_type = _OV_TYPE_MAP.get(raw_type, raw_type)
            cat = layer_category(layer_type)
            layer_name = xml_layer.get("name", f"{raw_type}_{xml_id}")

            data_elem = xml_layer.find("data")
            attrs = _parse_attributes(data_elem)

            # Input / output shapes
            in_shapes, out_shapes = [], []
            in_port = xml_layer.find("input")
            out_port = xml_layer.find("output")

            if in_port is not None:
                for port in in_port.findall("port"):
                    sh = _parse_shape(port)
                    if sh:
                        in_shapes.append(sh)
                    precision = port.get("precision", "FP32")
                    n = int(np.prod(sh)) if sh else 0
                    dtype_counts[precision] = dtype_counts.get(precision, 0) + n

            if out_port is not None:
                for port in out_port.findall("port"):
                    sh = _parse_shape(port)
                    if sh:
                        out_shapes.append(sh)

            # Rough param count for weighted layers
            params = 0
            if raw_type in ("Convolution", "GroupConvolution") and in_shapes:
                oc = int(attrs.get("output", 0) or 0)
                ic = in_shapes[0][1] if len(in_shapes[0]) > 1 else 0
                kh, kw = 1, 1
                strides = attrs.get("strides", "")
                dilations = attrs.get("dilations", "")
                kernel_str = attrs.get("kernel", "")
                if kernel_str:
                    parts = [int(x) for x in kernel_str.split(",") if x.strip()]
                    kh = parts[0] if parts else 1
                    kw = parts[1] if len(parts) > 1 else kh
                params = oc * ic * kh * kw
            elif raw_type in ("MatMul", "FullyConnected") and in_shapes:
                if len(in_shapes) >= 1:
                    s = in_shapes[0]
                    params = int(np.prod(s[1:])) if len(s) > 1 else 0

            total_params += params
            node_id = f"layer_{xml_id}"
            id_map[xml_id] = node_id

            nodes.append(LayerNode(
                id=node_id,
                name=layer_name,
                layer_type=layer_type,
                category=cat,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                total_params=params,
                trainable_params=params,
                activation=layer_type if cat == "activation" else None,
                details=attrs,
            ))

        # Build edges
        edges: List[Tuple[str, str]] = []
        if edges_elem is not None:
            seen: set = set()
            for edge in edges_elem:
                src_id = edge.get("from-layer", "")
                tgt_id = edge.get("to-layer", "")
                if src_id in id_map and tgt_id in id_map:
                    e = (id_map[src_id], id_map[tgt_id])
                    if e not in seen:
                        seen.add(e)
                        edges.append(e)

        # Dominant precision
        _OV_PREC_TO_DTYPE = {
            "FP32": "float32", "FP16": "float16", "BF16": "bfloat16",
            "I8": "int8", "U8": "uint8", "I32": "int32", "I64": "int64",
        }
        dominant_prec = max(dtype_counts, key=dtype_counts.__getitem__) if dtype_counts else "FP32"
        weight_dtype = _OV_PREC_TO_DTYPE.get(dominant_prec, "float32")

        # IO shapes — first Input and last Result nodes
        in_shape, out_shape = [], []
        for n in nodes:
            if n.layer_type == "Input" and n.output_shapes and not in_shape:
                in_shape = n.output_shapes[0]
            if n.layer_type == "Output" and n.input_shapes and not out_shape:
                out_shape = n.input_shapes[0]

        file_mb = os.path.getsize(self._xml_path) / (1024 ** 2)
        if self._bin_path:
            file_mb += os.path.getsize(self._bin_path) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="OpenVINO IR",
            model_name=net_name or self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        if self._ov_model is None:
            raise NotImplementedError(
                "OpenVINO inference requires the 'openvino' package. "
                "Install it with: pip install openvino"
            )
        try:
            from openvino.runtime import Core
            core = Core()
            compiled = core.compile_model(self._ov_model, "CPU")
            infer_req = compiled.create_infer_request()

            # Preprocess image
            inp = compiled.inputs[0]
            shape = inp.shape
            h = shape[2] if len(shape) > 2 else 224
            w = shape[3] if len(shape) > 3 else 224

            from PIL import Image
            img = Image.fromarray(image).convert("RGB").resize((w, h))
            arr = np.array(img).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            arr = ((arr - mean) / std).transpose(2, 0, 1)[np.newaxis]

            result = infer_req.infer({0: arr})
            out = list(result.values())[0]
            node_id = "output_0"
            return {
                node_id: {
                    "shape": list(out.shape),
                    "stats": {
                        "min": round(float(out.min()), 4),
                        "max": round(float(out.max()), 4),
                        "mean": round(float(out.mean()), 4),
                        "std": round(float(out.std()), 4),
                    },
                }
            }
        except Exception as e:
            raise RuntimeError(f"OpenVINO inference failed: {e}") from e

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Per-layer feature maps are not supported for OpenVINO IR.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
