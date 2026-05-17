"""
PaddlePaddle loader — inspects Paddle static inference models (.pdmodel + .pdiparams).

Requires the paddlepaddle package (optional).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


_PADDLE_TYPE_MAP = {
    "conv2d":                       "Conv2d",
    "depthwise_conv2d":             "DepthwiseConv2d",
    "conv2d_transpose":             "ConvTranspose2d",
    "conv3d":                       "Conv3d",
    "batch_norm":                   "BatchNorm2d",
    "group_norm":                   "GroupNorm",
    "layer_norm":                   "LayerNorm",
    "instance_norm":                "InstanceNorm",
    "relu":                         "ReLU",
    "relu6":                        "ReLU6",
    "leaky_relu":                   "LeakyReLU",
    "prelu":                        "PReLU",
    "sigmoid":                      "Sigmoid",
    "tanh":                         "Tanh",
    "hard_sigmoid":                 "HardSigmoid",
    "hard_swish":                   "Hardswish",
    "swish":                        "SiLU",
    "gelu":                         "GELU",
    "mish":                         "Mish",
    "softmax":                      "Softmax",
    "pool2d":                       "Pool",
    "adaptive_pool2d":              "AdaptiveAvgPool2d",
    "max_pool2d":                   "MaxPool2d",
    "avg_pool2d":                   "AvgPool2d",
    "global_max_pool2d":            "AdaptiveMaxPool2d",
    "global_avg_pool2d":            "AdaptiveAvgPool2d",
    "linear":                       "Linear",
    "matmul":                       "Linear",
    "matmul_v2":                    "Linear",
    "fc":                           "Linear",
    "mul":                          "Linear",
    "bilinear_interp":              "Upsample",
    "bilinear_interp_v2":           "Upsample",
    "nearest_interp":               "Upsample",
    "nearest_interp_v2":            "Upsample",
    "concat":                       "Concat",
    "elementwise_add":              "Add",
    "elementwise_mul":              "Mul",
    "elementwise_sub":              "Sub",
    "elementwise_div":              "Div",
    "reshape":                      "Reshape",
    "reshape2":                     "Reshape",
    "flatten":                      "Flatten",
    "flatten_contiguous_range":     "Flatten",
    "squeeze":                      "Squeeze",
    "squeeze2":                     "Squeeze",
    "unsqueeze":                    "Unsqueeze",
    "unsqueeze2":                   "Unsqueeze",
    "transpose":                    "Permute",
    "transpose2":                   "Permute",
    "split":                        "Split",
    "slice":                        "Slice",
    "pad":                          "Pad",
    "pad3d":                        "Pad",
    "dropout":                      "Dropout",
    "embedding":                    "Embedding",
    "lookup_table":                 "Embedding",
    "lookup_table_v2":              "Embedding",
    "lstm":                         "LSTM",
    "rnn":                          "RNN",
    "gru":                          "GRU",
    "multihead_attention":          "Attention",
    "scale":                        "Scale",
    "cast":                         "Cast",
    "gather":                       "Gather",
    "fill_constant":                "Constant",
    "feed":                         "Input",
    "fetch":                        "Output",
}


def _try_import_paddle():
    try:
        import paddle
        return paddle
    except ImportError:
        raise ImportError(
            "PaddlePaddle is required to inspect .pdmodel files. "
            "Install it with: pip install paddlepaddle  "
            "(or paddlepaddle-gpu for GPU support)"
        )


class PaddleLoader(BaseLoader):
    """Loads and inspects PaddlePaddle static inference models."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._model_dir: str = ""
        self._program = None
        self._feed_vars: List = []
        self._fetch_vars: List = []
        self._predictor = None

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        paddle = _try_import_paddle()
        p = Path(path)

        # Accept: directory, *.pdmodel file, or prefix (no extension)
        if p.is_dir():
            self._model_dir = str(p)
            self.model_name = p.name
        elif p.suffix.lower() == ".pdmodel":
            self._model_dir = str(p.parent)
            self.model_name = p.stem
        else:
            # Treat as a prefix — look for <prefix>.pdmodel
            if p.with_suffix(".pdmodel").exists():
                self._model_dir = str(p.parent)
                self.model_name = p.name
            elif p.is_dir():
                self._model_dir = str(p)
                self.model_name = p.name
            else:
                raise FileNotFoundError(f"Cannot locate .pdmodel at: {path}")

        self.path = self._model_dir

        # Load program using paddle.static
        paddle.enable_static()
        exe = paddle.static.Executor(paddle.CPUPlace())
        try:
            prog, self._feed_vars, self._fetch_vars = (
                paddle.static.load_inference_model(
                    path_prefix=os.path.join(self._model_dir, self.model_name),
                    executor=exe,
                )
            )
            self._program = prog
        except Exception:
            # Fallback: load from directory with default names
            try:
                prog, self._feed_vars, self._fetch_vars = (
                    paddle.static.load_inference_model(
                        path_prefix=self._model_dir,
                        executor=exe,
                    )
                )
                self._program = prog
            except Exception as e:
                raise RuntimeError(f"PaddlePaddle model load failed: {e}") from e

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        assert self._program is not None

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0

        # Map from output variable name → node id for edge building
        var_to_node: Dict[str, str] = {}
        seen_edges: set = set()

        for op_idx, op in enumerate(self._program.global_block().ops):
            raw_type = op.type
            layer_type = _PADDLE_TYPE_MAP.get(raw_type, raw_type)
            cat = layer_category(layer_type)
            node_id = f"op_{op_idx}"

            # Input/output variable names
            input_names = sum(op.input_arg_names, []) if hasattr(op, "input_arg_names") else []
            output_names = sum(op.output_arg_names, []) if hasattr(op, "output_arg_names") else []

            # Collect shapes from global block variables
            block = self._program.global_block()
            in_shapes = []
            out_shapes = []
            for vname in (input_names if isinstance(input_names, list) else []):
                if vname in block.vars:
                    shape = list(block.vars[vname].shape)
                    in_shapes.append(shape)
            for vname in (output_names if isinstance(output_names, list) else []):
                if vname in block.vars:
                    shape = list(block.vars[vname].shape)
                    out_shapes.append(shape)
                var_to_node[vname] = node_id

            # Param count for weighted ops
            params = 0
            attr_names = op.attr_names
            if raw_type in ("conv2d", "depthwise_conv2d") and out_shapes:
                # Rough estimate from filter shape if available
                pass  # attrs don't include weight data size directly
            total_params += params

            attrs: Dict[str, Any] = {}
            for aname in (attr_names if attr_names else []):
                try:
                    attrs[aname] = op.attr(aname)
                except Exception:
                    pass

            nodes.append(LayerNode(
                id=node_id,
                name=f"{raw_type}_{op_idx}",
                layer_type=layer_type,
                category=cat,
                input_shapes=in_shapes[:4],
                output_shapes=out_shapes[:4],
                total_params=params,
                trainable_params=params,
                activation=layer_type if cat == "activation" else None,
                details=attrs,
            ))

            # Wire edges
            for vname in (input_names if isinstance(input_names, list) else []):
                if vname in var_to_node:
                    src = var_to_node[vname]
                    if src != node_id:
                        e = (src, node_id)
                        if e not in seen_edges:
                            seen_edges.add(e)
                            edges.append(e)

        # Feed / fetch shapes
        in_shape = []
        out_shape = []
        try:
            block = self._program.global_block()
            if self._feed_vars:
                fv = self._feed_vars[0]
                if hasattr(fv, "shape"):
                    in_shape = list(fv.shape)
            if self._fetch_vars:
                fv = self._fetch_vars[-1]
                if hasattr(fv, "shape"):
                    out_shape = list(fv.shape)
        except Exception:
            pass

        # Count actual trainable params
        try:
            paddle = _try_import_paddle()
            for var in self._program.global_block().vars.values():
                if var.persistable and var.name not in ("feed", "fetch"):
                    total_params += int(np.prod(var.shape))
        except Exception:
            pass

        file_mb = 0.0
        for ext in (".pdmodel", ".pdiparams"):
            candidate = os.path.join(self._model_dir, self.model_name + ext)
            if os.path.exists(candidate):
                file_mb += os.path.getsize(candidate) / (1024 ** 2)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="PaddlePaddle",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=total_params,
            model_size_mb=round(file_mb, 2),
            input_shape=in_shape,
            output_shape=out_shape,
            weight_dtype="float32",
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        if self._program is None:
            raise RuntimeError("Model not loaded.")
        raise NotImplementedError(
            "PaddlePaddle inference via model-inspector is not yet implemented."
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for PaddlePaddle format.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
