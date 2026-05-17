"""
Approximate FLOPs, memory footprint, and receptive-field estimation.

FLOPs approximation (multiply-accumulate counted as 2 ops):
  Conv2d  : 2 * in_channels * out_channels * kernel_H * kernel_W
  Linear  : 2 * in_features * out_features

Memory (float32):
  memory_bytes = num_params * 4

Receptive field (sequential approximation):
  Accumulated product of kernel_size * stride across all preceding conv layers.
  Only meaningful for purely sequential architectures; returned as None when the
  layer is not a convolution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..loaders.base import ModelGraph


def compute_flops(loader: Any, graph: ModelGraph) -> Dict[str, Any]:
    """
    Estimate per-layer FLOPs, memory, and receptive field.

    Parameters
    ----------
    loader : PyTorchLoader
        Fully initialised loader.
    graph  : ModelGraph
        Graph object as returned by loader.build_graph().

    Returns
    -------
    {
        "layers": {
            "layer_id": {
                "flops":           int,
                "memory_bytes":    int,
                "receptive_field": int | null
            },
            ...
        },
        "total_flops":     int,
        "total_memory_mb": float
    }
    """
    nodes = graph.nodes

    # Build a quick node-id → node lookup
    node_map = {n.id: n for n in nodes}

    total_flops = 0
    total_memory_bytes = 0

    # Running receptive field accumulator for conv layers (sequential model approx)
    accumulated_rf = 1   # starts at 1 pixel

    layers_result: Dict[str, Any] = {}

    for node in nodes:
        details = node.details or {}
        layer_type = node.layer_type
        total_params = node.total_params

        flops = 0
        rf: Optional[int] = None

        if layer_type in ("Conv2d", "Conv1d", "Conv3d",
                          "ConvTranspose2d", "ConvTranspose1d", "ConvTranspose3d"):
            # Extract kernel dimensions
            in_ch = details.get("in_channels", 0)
            out_ch = details.get("out_channels", 0)

            raw_kernel = details.get("kernel_size", 1)
            if isinstance(raw_kernel, (list, tuple)):
                kH, kW = int(raw_kernel[0]), int(raw_kernel[-1])
            else:
                kH = kW = int(raw_kernel)

            flops = 2 * int(in_ch) * int(out_ch) * kH * kW

            # Receptive field: accumulate kH * stride across preceding conv layers
            raw_stride = details.get("stride", 1)
            if isinstance(raw_stride, (list, tuple)):
                stride = int(raw_stride[0])
            else:
                stride = int(raw_stride)

            rf = accumulated_rf * kH
            # Update accumulator: next layer's RF will see stride times more pixels
            accumulated_rf = accumulated_rf * stride

        elif layer_type in ("Linear",):
            in_f = details.get("in_features", 0)
            out_f = details.get("out_features", 0)
            flops = 2 * int(in_f) * int(out_f)
            # rf stays None for fully-connected layers

        # Memory: float32 = 4 bytes per parameter
        memory_bytes = int(total_params) * 4

        total_flops += flops
        total_memory_bytes += memory_bytes

        layers_result[node.id] = {
            "flops": flops,
            "memory_bytes": memory_bytes,
            "receptive_field": rf,
        }

    total_memory_mb = round(total_memory_bytes / (1024 ** 2), 4)

    return {
        "layers": layers_result,
        "total_flops": total_flops,
        "total_memory_mb": total_memory_mb,
    }
