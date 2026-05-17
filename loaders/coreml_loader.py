"""
CoreML loader — inspects Apple .mlpackage / .mlmodel files.

Requires coremltools (optional).  On non-macOS platforms inference is not
available but full graph inspection works.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# CoreML NeuralNetwork layer type → canonical name
# ---------------------------------------------------------------------------
_NN_TYPE_MAP = {
    "convolution":       "Conv2d",
    "innerProduct":      "Linear",
    "batchnorm":         "BatchNorm2d",
    "activation":        "Activation",
    "pooling":           "Pool",
    "upsample":          "Upsample",
    "reshape":           "Reshape",
    "flatten":           "Flatten",
    "concat":            "Concat",
    "add":               "Add",
    "multiply":          "Mul",
    "split":             "Split",
    "permute":           "Permute",
    "slice":             "Slice",
    "reduce":            "Reduce",
    "embedding":         "Embedding",
    "sequenceRepeat":    "Repeat",
    "unary":             "Unary",
    "softmax":           "Softmax",
    "softmaxND":         "Softmax",
    "sigmoid":           "Sigmoid",
    "tanh":              "Tanh",
    "relu":              "ReLU",
    "elu":               "ELU",
    "gelu":              "GELU",
    "clip":              "Clip",
    "l2normalize":       "L2Norm",
    "mvn":               "MVN",
    "bias":              "Bias",
    "scale":             "Scale",
    "lrn":               "LRN",
    "crop":              "Crop",
    "padding":           "Pad",
    "resizeBilinear":    "Upsample",
    "cropResize":        "CropResize",
    "dot":               "Dot",
    "matmul":            "Linear",
    "attention":         "Attention",
    "layerNormalization": "LayerNorm",
    "normalizeLayer":    "Norm",
}

# CoreML activation function enum → name
_ACTIVATION_MAP = {
    0: "Linear", 1: "ReLU", 2: "LeakyReLU", 3: "ThresholdedReLU",
    4: "PReLU", 5: "Tanh", 6: "ScaledTanh", 7: "Sigmoid",
    8: "SigmoidHard", 9: "ELU", 10: "Softsign", 11: "Softplus",
    12: "ParametricSoftplus",
}


def _try_import_coremltools():
    try:
        import coremltools as ct
        return ct
    except ImportError:
        raise ImportError(
            "coremltools is required to inspect CoreML models. "
            "Install it with: pip install coremltools"
        )


def _shape_from_coreml(shape_proto) -> List[int]:
    """Convert CoreML ShapeRange or specific Shape to a list of ints."""
    try:
        dims = []
        for d in shape_proto.dimArray:
            dims.append(d.size)
        return dims
    except Exception:
        return []


class CoreMLLoader(BaseLoader):
    """Loads and inspects Apple CoreML .mlpackage / .mlmodel files."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._ct_model = None
        self._spec = None

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        p = Path(path)
        self.model_name = p.stem
        ct = _try_import_coremltools()
        self._ct_model = ct.models.MLModel(path)
        self._spec = self._ct_model.get_spec()

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        assert self._spec is not None
        spec = self._spec

        # Determine model type
        model_type = spec.WhichOneof("Type")

        if model_type == "neuralNetwork":
            return self._build_from_nn(spec.neuralNetwork)
        elif model_type == "neuralNetworkClassifier":
            return self._build_from_nn(spec.neuralNetworkClassifier)
        elif model_type == "neuralNetworkRegressor":
            return self._build_from_nn(spec.neuralNetworkRegressor)
        elif model_type == "mlProgram":
            return self._build_from_mlprogram(spec.mlProgram)
        elif model_type == "pipeline":
            return self._build_from_pipeline(spec.pipeline)
        else:
            # Minimal stub for unsupported types
            return self._build_stub(model_type or "unknown")

    def _build_from_nn(self, nn) -> ModelGraph:
        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0

        output_to_idx: Dict[str, int] = {}

        for idx, layer in enumerate(nn.layers):
            layer_field = layer.WhichOneof("layer")
            layer_type = _NN_TYPE_MAP.get(layer_field, layer_field or "Unknown")
            cat = layer_category(layer_type)
            node_id = f"layer_{idx}"

            # Count params
            params = self._count_nn_params(layer, layer_field)
            total_params += params

            # Activation for activation layers
            activation = None
            if layer_field == "activation":
                act_layer = layer.activation
                act_type = act_layer.WhichOneof("NonlinearityType")
                activation = act_type or "activation"
                layer_type = activation.capitalize()

            nodes.append(LayerNode(
                id=node_id,
                name=layer.name or f"{layer_type}_{idx}",
                layer_type=layer_type,
                category=cat,
                input_shapes=[],
                output_shapes=[],
                total_params=params,
                trainable_params=params,
                activation=activation,
                details={},
            ))

            for out_name in layer.output:
                output_to_idx[out_name] = idx

        # Wire edges
        for idx, layer in enumerate(nn.layers):
            for inp_name in layer.input:
                if inp_name in output_to_idx:
                    src = output_to_idx[inp_name]
                    if src != idx:
                        e = (f"layer_{src}", f"layer_{idx}")
                        if e not in edges:
                            edges.append(e)

        # Input / output shapes from description
        in_shape = self._first_io_shape(self._spec.description.input)
        out_shape = self._first_io_shape(self._spec.description.output)

        file_mb = os.path.getsize(self.path) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="CoreML",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype="float32",
        )

    def _build_from_mlprogram(self, prog) -> ModelGraph:
        """Build graph from newer MLProgram spec (basic)."""
        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0

        for fn_name, fn in prog.functions.items():
            for blk_name, block in fn.block_specializations.items():
                for op_idx, op in enumerate(block.operations):
                    node_id = f"op_{op_idx}"
                    op_type = op.type or "unknown"
                    cat = layer_category(op_type)

                    nodes.append(LayerNode(
                        id=node_id,
                        name=op.type,
                        layer_type=op_type,
                        category=cat,
                        input_shapes=[],
                        output_shapes=[],
                        total_params=0,
                        trainable_params=0,
                        activation=None,
                        details={},
                    ))
                    if op_idx > 0:
                        edges.append((f"op_{op_idx - 1}", node_id))
            break  # only first function

        file_mb = os.path.getsize(self.path) / (1024 ** 2)
        in_shape = self._first_io_shape(self._spec.description.input)
        out_shape = self._first_io_shape(self._spec.description.output)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="CoreML (MLProgram)",
            model_name=self.model_name,
            total_params=0,
            trainable_params=0,
            model_size_mb=round(file_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype="float32",
        )

    def _build_from_pipeline(self, pipeline) -> ModelGraph:
        """Represent a pipeline as a linear sequence of sub-model stubs."""
        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []

        for idx, _ in enumerate(pipeline.models):
            node_id = f"stage_{idx}"
            nodes.append(LayerNode(
                id=node_id,
                name=f"Pipeline stage {idx}",
                layer_type="Pipeline",
                category="other",
                input_shapes=[], output_shapes=[],
                total_params=0, trainable_params=0,
                activation=None, details={},
            ))
            if idx > 0:
                edges.append((f"stage_{idx - 1}", node_id))

        file_mb = os.path.getsize(self.path) / (1024 ** 2)
        return ModelGraph(
            nodes=nodes, edges=edges,
            framework="CoreML Pipeline",
            model_name=self.model_name,
            total_params=0, trainable_params=0,
            model_size_mb=round(file_mb, 2),
            input_shape=[], output_shape=[],
            weight_dtype="float32",
        )

    def _build_stub(self, model_type: str) -> ModelGraph:
        file_mb = os.path.getsize(self.path) / (1024 ** 2)
        node = LayerNode(
            id="model_0", name=model_type, layer_type=model_type,
            category="other", input_shapes=[], output_shapes=[],
            total_params=0, trainable_params=0, activation=None, details={},
        )
        return ModelGraph(
            nodes=[node], edges=[],
            framework=f"CoreML ({model_type})",
            model_name=self.model_name,
            total_params=0, trainable_params=0,
            model_size_mb=round(file_mb, 2),
            input_shape=[], output_shape=[],
            weight_dtype="float32",
        )

    @staticmethod
    def _count_nn_params(layer, layer_field: Optional[str]) -> int:
        if layer_field == "convolution":
            c = layer.convolution
            oc = c.outputChannels
            ic = c.kernelChannels
            kh = c.kernelSize[0] if c.kernelSize else 1
            kw = c.kernelSize[1] if len(c.kernelSize) > 1 else kh
            return oc * ic * kh * kw + (oc if c.hasBias else 0)
        if layer_field == "innerProduct":
            ip = layer.innerProduct
            return ip.outputChannels * ip.inputChannels + (
                ip.outputChannels if ip.hasBias else 0)
        if layer_field == "embedding":
            e = layer.embedding
            return e.inputDim * e.outputChannels
        return 0

    @staticmethod
    def _first_io_shape(io_features) -> List[int]:
        try:
            for feat in io_features:
                t = feat.type
                if t.HasField("multiArrayType"):
                    mat = t.multiArrayType
                    return list(mat.shape)
                if t.HasField("imageType"):
                    img = t.imageType
                    return [1, 3, img.height, img.width]
        except Exception:
            pass
        return []

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        if sys.platform != "darwin":
            raise NotImplementedError(
                "CoreML inference is only available on macOS. "
                "Graph inspection still works on all platforms."
            )
        raise NotImplementedError(
            "CoreML inference via model-inspector is not yet implemented. "
            "Use Xcode or the coremltools predict() API directly."
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for CoreML format.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
