"""
GGUF loader — inspects llama.cpp / ggml .gguf model files.

GGUF is the standard weight+metadata format for quantized LLMs (llama, mistral,
phi, gemma, …).  This loader parses the binary header in pure Python — no
external library required for graph inspection.  Quantised weight statistics
are intentionally skipped because de-quantising is expensive and the values are
not directly comparable to fp32 norms.
"""

import io
import os
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


# ---------------------------------------------------------------------------
# GGUF type enums
# ---------------------------------------------------------------------------
_GGUF_VALUE_TYPE = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16",
    4: "uint32", 5: "int32", 6: "float32", 7: "bool",
    8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64",
}

_GGML_TYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16",
}

_GGML_TYPE_BITS_PER_WEIGHT = {
    "F32": 32, "F16": 16, "BF16": 16,
    "Q4_0": 4.5, "Q4_1": 5.0,
    "Q5_0": 5.5, "Q5_1": 6.0,
    "Q8_0": 8.5,
    "Q2_K": 2.625, "Q3_K": 3.4375, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5,
    "IQ1_S": 1.5625, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125,
    "IQ3_XXS": 3.0625, "IQ3_S": 3.4375,
    "IQ4_NL": 4.5, "IQ4_XS": 4.25,
}


# ---------------------------------------------------------------------------
# Binary parser
# ---------------------------------------------------------------------------
class _GGUFReader:
    """Minimal pure-Python GGUF reader that extracts header metadata only."""

    def __init__(self, path: str):
        self.path = path
        self.metadata: Dict[str, Any] = {}
        self.tensors: List[Dict[str, Any]] = []   # {name, shape, ggml_type}
        self._parse()

    def _parse(self):
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file (magic={magic!r})")
            version = struct.unpack("<I", f.read(4))[0]
            if version not in (1, 2, 3):
                raise ValueError(f"Unsupported GGUF version {version}")
            n_tensors = struct.unpack("<Q", f.read(8))[0]
            n_kv = struct.unpack("<Q", f.read(8))[0]

            # Read key-value metadata
            for _ in range(n_kv):
                try:
                    key = self._read_string(f)
                    vtype = struct.unpack("<I", f.read(4))[0]
                    value = self._read_value(f, vtype)
                    self.metadata[key] = value
                except Exception:
                    break   # stop on parse error — rest is best-effort

            # Read tensor infos
            for _ in range(n_tensors):
                try:
                    name = self._read_string(f)
                    n_dims = struct.unpack("<I", f.read(4))[0]
                    dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
                    ggml_type = struct.unpack("<I", f.read(4))[0]
                    _offset = struct.unpack("<Q", f.read(8))[0]
                    self.tensors.append({
                        "name": name,
                        "shape": dims,
                        "ggml_type": ggml_type,
                        "type_name": _GGML_TYPE.get(ggml_type, f"type_{ggml_type}"),
                    })
                except Exception:
                    break

    @staticmethod
    def _read_string(f) -> str:
        length = struct.unpack("<Q", f.read(8))[0]
        return f.read(length).decode("utf-8", errors="replace")

    def _read_value(self, f, vtype: int) -> Any:
        if vtype == 0:  return struct.unpack("<B", f.read(1))[0]  # uint8
        if vtype == 1:  return struct.unpack("<b", f.read(1))[0]  # int8
        if vtype == 2:  return struct.unpack("<H", f.read(2))[0]  # uint16
        if vtype == 3:  return struct.unpack("<h", f.read(2))[0]  # int16
        if vtype == 4:  return struct.unpack("<I", f.read(4))[0]  # uint32
        if vtype == 5:  return struct.unpack("<i", f.read(4))[0]  # int32
        if vtype == 6:  return struct.unpack("<f", f.read(4))[0]  # float32
        if vtype == 7:  return bool(struct.unpack("<B", f.read(1))[0])  # bool
        if vtype == 8:  return self._read_string(f)               # string
        if vtype == 9:                                             # array
            elem_type = struct.unpack("<I", f.read(4))[0]
            count = struct.unpack("<Q", f.read(8))[0]
            # Cap at 256 elements to avoid spending time on huge arrays
            values = [self._read_value(f, elem_type) for _ in range(min(count, 256))]
            if count > 256:
                # Skip remaining bytes
                _elem_size = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
                sz = _elem_size.get(elem_type, 0)
                if sz:
                    f.seek(sz * (count - 256), 1)
            return values
        if vtype == 10: return struct.unpack("<Q", f.read(8))[0]  # uint64
        if vtype == 11: return struct.unpack("<q", f.read(8))[0]  # int64
        if vtype == 12: return struct.unpack("<d", f.read(8))[0]  # float64
        raise ValueError(f"Unknown GGUF value type {vtype}")


# ---------------------------------------------------------------------------
# Layer name classification
# ---------------------------------------------------------------------------
def _infer_type(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["attn_q", "attn_k", "attn_v", "attn_output",
                              "q_proj", "k_proj", "v_proj", "o_proj",
                              "self_attn", "wq", "wk", "wv", "wo", "c_attn"]):
        return "Attention"
    if any(k in n for k in ["ffn_gate", "ffn_up", "ffn_down",
                              "feed_forward", "mlp", "c_fc", "c_proj"]):
        return "MLP"
    if any(k in n for k in ["norm", "ln_", "layer_norm", "attn_norm",
                              "ffn_norm", "input_norm", "post_norm"]):
        return "Norm"
    if any(k in n for k in ["embed", "token_emb", "wte", "wpe",
                              "tok_embeddings"]):
        return "Embedding"
    if any(k in n for k in ["output", "lm_head", "classifier"]):
        return "Linear"
    return "Tensor"


class GGUFLoader(BaseLoader):
    """Inspects .gguf quantised LLM weight files."""

    def __init__(self):
        self.path: str = ""
        self.model_name: str = ""
        self._reader: Optional[_GGUFReader] = None

    # ------------------------------------------------------------------
    def load(self, path: str) -> None:
        self.path = path
        self.model_name = Path(path).stem
        self._reader = _GGUFReader(path)

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        assert self._reader is not None
        reader = self._reader
        meta = reader.metadata

        # Architecture name for framework label
        arch = meta.get("general.architecture", "unknown")
        model_name = meta.get("general.name", self.model_name) or self.model_name

        # Group tensors by "block prefix"
        groups: Dict[str, List[Dict]] = defaultdict(list)
        for t in reader.tensors:
            parts = t["name"].split(".")
            group = ".".join(parts[:-1]) if len(parts) > 1 else t["name"]
            groups[group].append(t)

        sorted_groups = sorted(groups.items())

        nodes: List[LayerNode] = []
        edges: List[Tuple[str, str]] = []
        total_params = 0
        quant_counts: Dict[str, int] = {}

        for idx, (group_name, tensors) in enumerate(sorted_groups):
            node_id = f"layer_{idx}"
            group_params = 0
            shapes = []

            for t in tensors:
                n_elems = int(np.prod(t["shape"])) if t["shape"] else 0
                group_params += n_elems
                shapes.append(t["shape"])
                tname = t["type_name"]
                quant_counts[tname] = quant_counts.get(tname, 0) + n_elems

            total_params += group_params
            layer_type = _infer_type(group_name)
            cat = layer_category(layer_type)
            leaf_names = [t["name"].split(".")[-1] for t in tensors]
            quant_types = list({t["type_name"] for t in tensors})

            nodes.append(LayerNode(
                id=node_id,
                name=group_name,
                layer_type=layer_type,
                category=cat,
                input_shapes=[],
                output_shapes=shapes,
                total_params=group_params,
                trainable_params=0,   # quantised = not directly trainable
                activation=None,
                details={
                    "tensors": leaf_names,
                    "quant_types": quant_types,
                },
            ))

            if idx > 0:
                edges.append((f"layer_{idx - 1}", node_id))

        # Dominant quantisation type
        dominant_type = (
            max(quant_counts, key=quant_counts.__getitem__)
            if quant_counts else "F32"
        )
        # Map to weight_dtype convention
        _type_to_dtype = {
            "F32": "float32", "F16": "float16", "BF16": "bfloat16",
            "I8": "int8", "I16": "int16", "I32": "int32",
        }
        weight_dtype = _type_to_dtype.get(dominant_type, dominant_type.lower())

        # Estimate file size in bits → MB (using known bits-per-weight)
        file_mb = os.path.getsize(self.path) / (1024 ** 2)

        # Enrich details with LLM metadata
        arch_prefix = arch if arch != "unknown" else ""
        llm_meta = {
            "architecture": arch,
            "context_length": meta.get(f"{arch_prefix}.context_length"),
            "embedding_length": meta.get(f"{arch_prefix}.embedding_length"),
            "block_count": meta.get(f"{arch_prefix}.block_count"),
            "head_count": meta.get(f"{arch_prefix}.head_count"),
            "head_count_kv": meta.get(f"{arch_prefix}.head_count_kv"),
            "feed_forward_length": meta.get(f"{arch_prefix}.feed_forward_length"),
            "vocab_size": meta.get(f"{arch_prefix}.vocab_size")
                          or meta.get("tokenizer.ggml.tokens_length"),
            "quant_distribution": {
                k: v for k, v in quant_counts.items()
                if v > 0
            },
        }

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework=f"GGUF ({arch})",
            model_name=model_name,
            total_params=total_params,
            trainable_params=0,
            model_size_mb=round(file_mb, 2),
            input_shape=[],
            output_shape=[],
            weight_dtype=weight_dtype,
        )

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        raise NotImplementedError(
            "GGUF is a quantised weights-only format. "
            "Run inference via llama.cpp or ollama."
        )

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        raise NotImplementedError("Feature maps are not available for GGUF format.")

    def get_weight_connections(self, attribution_scores: dict) -> list:
        return []
