import io
import base64
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchinfo import summary as torchinfo_summary

from .base import BaseLoader, LayerNode, ModelGraph, layer_category


_LEAF_TYPES = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d,
    nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
    nn.Linear,
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d,
    nn.ReLU, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU,
    nn.Sigmoid, nn.Tanh, nn.Softmax, nn.LogSoftmax,
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
    nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
    nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
    nn.Dropout, nn.Dropout2d,
    nn.Upsample,
    nn.Embedding,
    nn.LSTM, nn.GRU, nn.RNN,
    nn.MultiheadAttention,
)


def _tensor_to_b64(t: torch.Tensor) -> str:
    from PIL import Image
    arr = t.cpu().float().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    arr = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _shape_list(x) -> List[int]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return list(x)


class PyTorchLoader(BaseLoader):
    def __init__(self):
        self.model: Optional[nn.Module] = None
        self.model_name: str = ""
        self.path: str = ""
        self._layer_order: List[str] = []      # ordered leaf module names
        self._layer_map: Dict[str, nn.Module] = {}
        self._inference_arrays: Dict[str, "torch.Tensor"] = {}

    def load(self, path: str) -> nn.Module:
        self.path = path
        self.model_name = Path(path).stem

        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except ModuleNotFoundError as e:
            missing = str(e)
            if "ultralytics" in missing:
                # Fall back to ultralytics loader
                return self._load_via_ultralytics(path)
            raise

        # Ultralytics YOLO checkpoint
        if isinstance(obj, dict) and "model" in obj:
            model = obj["model"]
            if hasattr(model, "float"):
                model = model.float()
        elif isinstance(obj, nn.Module):
            model = obj
        elif isinstance(obj, dict):
            raise ValueError(
                "Loaded file is a state-dict without architecture. "
                "Please provide the full model file."
            )
        else:
            model = obj

        model.eval()
        self.model = model
        self._index_layers()
        return model

    def _load_via_ultralytics(self, path: str) -> nn.Module:
        from ultralytics import YOLO
        yolo = YOLO(path)
        model = yolo.model.float()
        model.eval()
        self.model = model
        self._index_layers()
        return model

    def _index_layers(self):
        self._layer_order = []
        self._layer_map = {}
        for name, module in self.model.named_modules():
            if name and isinstance(module, _LEAF_TYPES):
                self._layer_order.append(name)
                self._layer_map[name] = module

    # ------------------------------------------------------------------
    def build_graph(self) -> ModelGraph:
        assert self.model is not None, "Call load() first"

        # Try to get shape info via torchinfo with a dummy input
        input_shape = self._guess_input_shape()
        info = None
        try:
            info = torchinfo_summary(
                self.model,
                input_size=input_shape,
                verbose=0,
                col_names=["input_size", "output_size", "num_params", "trainable"],
            )
        except Exception:
            pass

        # Build a name→LayerInfo map from torchinfo if available
        ti_map: Dict[str, Any] = {}
        if info:
            for layer in info.summary_list:
                ti_map[layer.var_name] = layer

        nodes: List[LayerNode] = []

        # Attempt real topology via torch.fx; fall back to sequential
        _fx_edges: Optional[List[Tuple[str, str]]] = None
        try:
            import torch.fx
            _traced = torch.fx.symbolic_trace(self.model)
            _fx_edges = _build_fx_edges(_traced, self._layer_order, self._layer_map)
        except Exception:
            pass
        edges: List[Tuple[str, str]] = []

        total_params = 0
        trainable_params = 0

        for idx, name in enumerate(self._layer_order):
            module = self._layer_map[name]
            type_name = type(module).__name__
            cat = layer_category(type_name)

            # Parameter counts
            tp = sum(p.numel() for p in module.parameters())
            tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total_params += tp
            trainable_params += tr

            # Shapes from torchinfo (best effort)
            in_shapes: List[List[int]] = []
            out_shapes: List[List[int]] = []
            short_name = name.split(".")[-1]
            for key, ti_layer in ti_map.items():
                if key == short_name or ti_layer.var_name == name:
                    if ti_layer.input_size:
                        in_shapes = [list(ti_layer.input_size)]
                    if ti_layer.output_size:
                        out_shapes = [list(ti_layer.output_size)]
                    break

            # Details
            details = _module_details(module)
            activation = _activation_name(module)

            node_id = f"layer_{idx}"
            nodes.append(LayerNode(
                id=node_id,
                name=name,
                layer_type=type_name,
                category=cat,
                input_shapes=in_shapes,
                output_shapes=out_shapes,
                total_params=tp,
                trainable_params=tr,
                activation=activation,
                details=details,
            ))

            if _fx_edges is None and idx > 0:
                edges.append((f"layer_{idx-1}", node_id))

        if _fx_edges is not None:
            edges = _fx_edges

        file_size_mb = os.path.getsize(self.path) / (1024 * 1024)

        return ModelGraph(
            nodes=nodes,
            edges=edges,
            framework="PyTorch",
            model_name=self.model_name,
            total_params=total_params,
            trainable_params=trainable_params,
            model_size_mb=round(file_size_mb, 2),
            input_shape=list(input_shape[1:]) if input_shape else [],
            output_shape=[],
            weight_dtype=self._detect_weight_dtype(),
        )

    def _detect_weight_dtype(self) -> str:
        """Return the dominant weight dtype as a human-readable string."""
        _DTYPE_NAMES = {
            torch.float32:  "float32",
            torch.float16:  "float16",
            torch.bfloat16: "bfloat16",
            torch.float64:  "float64",
            torch.int8:     "int8",
            torch.uint8:    "uint8",
            torch.int32:    "int32",
            torch.int16:    "int16",
        }
        counts: Dict[str, int] = {}
        for p in self.model.parameters():
            name = _DTYPE_NAMES.get(p.dtype, str(p.dtype).replace("torch.", ""))
            counts[name] = counts.get(name, 0) + p.numel()
        if not counts:
            return "unknown"
        return max(counts, key=counts.__getitem__)

    # ------------------------------------------------------------------
    def run_inference(self, image: np.ndarray) -> Dict[str, Any]:
        assert self.model is not None
        self.model.eval()

        input_shape = self._guess_input_shape()
        tensor = _preprocess_image(image, input_shape)

        feature_maps: Dict[str, torch.Tensor] = {}
        hooks = []

        for idx, name in enumerate(self._layer_order):
            module = self._layer_map[name]
            node_id = f"layer_{idx}"

            def _hook(mod, inp, out, nid=node_id):
                if isinstance(out, torch.Tensor):
                    feature_maps[nid] = out.detach().cpu()

            hooks.append(module.register_forward_hook(_hook))

        try:
            with torch.no_grad():
                self.model(tensor)
        except Exception as e:
            # Some models (e.g. detection) return complex outputs — still ok
            pass
        finally:
            for h in hooks:
                h.remove()

        self._inference_arrays = {}
        result: Dict[str, Any] = {}
        for node_id, fmap in feature_maps.items():
            self._inference_arrays[node_id] = fmap   # keep raw tensor
            result[node_id] = _stats_only(fmap)      # stats only, no images

        return result

    def get_feature_map(self, layer_id: str) -> Dict[str, Any]:
        """Encode the cached feature map tensor for *layer_id* to base64 PNGs."""
        if layer_id not in self._inference_arrays:
            raise KeyError(layer_id)
        return _encode_feature_map(self._inference_arrays[layer_id])

    # ------------------------------------------------------------------
    def run_attribution(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Gradient-weighted activation importance per layer.
        Tells you which neurons contributed most to the top prediction.
        Returns per-layer: importance score + per-channel scores (for neuron path view).
        """
        assert self.model is not None
        self.model.eval()

        input_shape = self._guess_input_shape()
        tensor = _preprocess_image(image, input_shape)
        tensor.requires_grad_(True)

        activations: Dict[str, torch.Tensor] = {}
        gradients: Dict[str, torch.Tensor] = {}
        fwd_hooks, bwd_hooks = [], []

        for idx, name in enumerate(self._layer_order):
            module = self._layer_map[name]
            node_id = f"layer_{idx}"

            def _fwd(mod, inp, out, nid=node_id):
                if isinstance(out, torch.Tensor):
                    activations[nid] = out  # keep graph for backward

            def _bwd(mod, grad_in, grad_out, nid=node_id):
                if grad_out and isinstance(grad_out[0], torch.Tensor):
                    gradients[nid] = grad_out[0].detach().cpu()

            fwd_hooks.append(module.register_forward_hook(_fwd))
            bwd_hooks.append(module.register_full_backward_hook(_bwd))

        try:
            output = self.model(tensor)

            # Derive a scalar target from whatever the model outputs
            if isinstance(output, (list, tuple)):
                flat = []
                for o in output:
                    if isinstance(o, torch.Tensor):
                        flat.append(o.reshape(-1))
                if flat:
                    target = torch.cat(flat).max()
                else:
                    target = None
            elif isinstance(output, torch.Tensor):
                target = output.reshape(-1).max()
            else:
                target = None

            if target is not None:
                target.backward()

        except Exception:
            pass
        finally:
            for h in fwd_hooks + bwd_hooks:
                h.remove()

        result: Dict[str, Any] = {}
        for node_id, act in activations.items():
            act_d = act.detach().cpu()
            grad = gradients.get(node_id)

            # Global importance score (scalar)
            if grad is not None and grad.shape == act_d.shape:
                importance = float((grad.abs() * act_d.abs()).mean())
            else:
                importance = float(act_d.abs().mean())

            # Per-channel scores (for neuron view colouring)
            channel_scores: List[float] = []
            if act_d.dim() == 4:          # [B, C, H, W]
                fm = act_d[0]              # [C, H, W]
                grad_fm = grad[0] if (grad is not None and grad.dim() == 4) else None
                for c in range(min(fm.shape[0], 64)):
                    if grad_fm is not None:
                        s = float((grad_fm[c].abs() * fm[c].abs()).mean())
                    else:
                        s = float(fm[c].abs().mean())
                    channel_scores.append(s)
            elif act_d.dim() == 2:         # [B, N] — linear
                fm = act_d[0]
                for n in range(min(fm.shape[0], 64)):
                    channel_scores.append(float(fm[n].abs()))

            result[node_id] = {
                "importance": round(importance, 8),
                "channel_scores": [round(s, 8) for s in channel_scores],
            }

        return result

    # ------------------------------------------------------------------
    def get_weight_connections(self, attribution_scores: dict) -> list:
        """
        For each consecutive pair of leaf layers that both have weights,
        score each connection (src_channel i → dst_channel j) as:
            score = attribution_scores[src_layer][i]
                    * |W[j, i]|.mean_over_spatial
                    * attribution_scores[dst_layer][j]

        Only the top 15 % of connections by score are returned, capped at
        500 total connections maximum.

        Parameters
        ----------
        attribution_scores : dict
            Mapping of layer_id → list of per-channel importance scores as
            produced by run_attribution() (the "channel_scores" sub-key).
            Pass an empty dict or None to get an empty list back.

        Returns
        -------
        list of dicts:
            [{"src_layer": str, "dst_layer": str,
              "src_ch": int, "dst_ch": int, "score": float}, ...]
        """
        if not attribution_scores:
            return []

        # Collect leaf layers that have .weight (attribution scores are optional —
        # layers missing attribution fall back to weight-magnitude-only scoring).
        weighted_layers: list = []  # list of (layer_id, name, module)
        for idx, name in enumerate(self._layer_order):
            module = self._layer_map[name]
            layer_id = f"layer_{idx}"
            if not (hasattr(module, "weight") and module.weight is not None):
                continue
            weighted_layers.append((layer_id, name, module))

        if len(weighted_layers) < 2:
            return []

        all_connections: list = []

        for pair_idx in range(len(weighted_layers) - 1):
            src_id, src_name, src_mod = weighted_layers[pair_idx]
            dst_id, dst_name, dst_mod = weighted_layers[pair_idx + 1]

            # Weight tensor of the destination layer: shape varies
            #   Conv2d  → [out_ch, in_ch, kH, kW]
            #   Linear  → [out_features, in_features]
            W = dst_mod.weight.detach().cpu().float()

            if W.dim() == 4:
                # [out_ch, in_ch, kH, kW] → mean over spatial → [out_ch, in_ch]
                W_2d = W.abs().mean(dim=(2, 3)).numpy()
            elif W.dim() == 2:
                W_2d = W.abs().numpy()
            else:
                # Unsupported weight shape — skip
                continue

            def _get_ch_scores(layer_id: str, W_row: np.ndarray) -> list:
                """Return per-channel importance scores, falling back to weight L1 norms."""
                raw = attribution_scores.get(layer_id)
                if isinstance(raw, dict):
                    scores = raw.get("channel_scores", [])
                elif raw is not None:
                    scores = list(raw)
                else:
                    scores = []
                if scores:
                    return scores
                # Fallback: use the mean absolute weight per output channel
                return W_row.mean(axis=1).tolist() if W_row.ndim == 2 else W_row.tolist()

            src_ch_scores = _get_ch_scores(src_id, W_2d.T)  # src uses incoming weights
            dst_ch_scores = _get_ch_scores(dst_id, W_2d)

            n_src = min(len(src_ch_scores), W_2d.shape[1])
            n_dst = min(len(dst_ch_scores), W_2d.shape[0])

            src_arr = np.array(src_ch_scores[:n_src], dtype=np.float64)
            dst_arr = np.array(dst_ch_scores[:n_dst], dtype=np.float64)
            W_sub = W_2d[:n_dst, :n_src]   # [n_dst, n_src]

            # Broadcast: score[j, i] = src[i] * W[j, i] * dst[j]
            score_matrix = src_arr[None, :] * W_sub * dst_arr[:, None]  # [n_dst, n_src]

            # Flatten and threshold at top 15 %
            flat_scores = score_matrix.ravel()
            if flat_scores.size == 0:
                continue

            threshold = np.percentile(flat_scores, 85.0)  # keep top 15 %
            keep_indices = np.argwhere(score_matrix >= threshold)

            for j, i in keep_indices:
                all_connections.append({
                    "src_layer": src_id,
                    "dst_layer": dst_id,
                    "src_ch": int(i),
                    "dst_ch": int(j),
                    "score": round(float(score_matrix[j, i]), 8),
                })

        # Sort descending by score and cap at 500
        all_connections.sort(key=lambda c: c["score"], reverse=True)
        return all_connections[:500]

    # ------------------------------------------------------------------
    def _guess_input_shape(self) -> tuple:
        # 1. Explicit env-var override
        shape_str = os.environ.get("MODEL_INSPECTOR_INPUT_SHAPE")
        if shape_str:
            try:
                return tuple(int(x) for x in shape_str.split(","))
            except ValueError:
                pass

        # 2. YOLO yaml
        if hasattr(self.model, "yaml") and isinstance(self.model.yaml, dict):
            imgsz = self.model.yaml.get("imgsz", 640)
            if isinstance(imgsz, (int, float)):
                sz = int(imgsz)
                return (1, 3, sz, sz)
            if isinstance(imgsz, (list, tuple)) and len(imgsz) >= 2:
                return (1, 3, int(imgsz[0]), int(imgsz[-1]))

        # 3. HuggingFace config
        if hasattr(self.model, "config"):
            cfg = self.model.config
            if hasattr(cfg, "image_size"):
                sz = cfg.image_size
                nc = getattr(cfg, "num_channels", 3)
                if isinstance(sz, int):
                    return (1, nc, sz, sz)
                if isinstance(sz, (list, tuple)):
                    return (1, nc, int(sz[0]), int(sz[-1]))
            # Text / sequence model
            if hasattr(cfg, "hidden_size") and hasattr(cfg, "max_position_embeddings"):
                seq_len = min(int(cfg.max_position_embeddings), 128)
                return (1, seq_len)

        # 4. timm default_cfg
        if hasattr(self.model, "default_cfg"):
            raw = self.model.default_cfg
            input_size = raw.get("input_size") if isinstance(raw, dict) else getattr(raw, "input_size", None)
            if input_size and len(input_size) == 3:
                return (1,) + tuple(int(x) for x in input_size)

        # 5. First convolutional layer in_channels
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                return (1, m.in_channels, 224, 224)
            if isinstance(m, nn.Conv1d):
                return (1, m.in_channels, 224)

        return (1, 3, 224, 224)


# ------------------------------------------------------------------
def _module_details(module: nn.Module) -> Dict:
    d = {}
    for attr in ["kernel_size", "stride", "padding", "dilation",
                  "groups", "in_channels", "out_channels",
                  "in_features", "out_features",
                  "num_features", "eps", "momentum",
                  "num_heads", "embed_dim", "p"]:
        if hasattr(module, attr):
            val = getattr(module, attr)
            # Make serializable
            if isinstance(val, torch.Tensor):
                val = val.tolist()
            elif isinstance(val, tuple):
                val = list(val)
            d[attr] = val
    return d


def _activation_name(module: nn.Module) -> Optional[str]:
    name_map = {
        nn.ReLU: "ReLU",
        nn.LeakyReLU: "LeakyReLU",
        nn.ELU: "ELU",
        nn.GELU: "GELU",
        nn.SiLU: "SiLU (Swish)",
        nn.Sigmoid: "Sigmoid",
        nn.Tanh: "Tanh",
        nn.Softmax: "Softmax",
        nn.LogSoftmax: "LogSoftmax",
    }
    return name_map.get(type(module))


def _preprocess_image(image: np.ndarray, input_shape: Tuple) -> torch.Tensor:
    from PIL import Image
    _, C, H, W = input_shape
    img = Image.fromarray(image).convert("RGB").resize((W, H))
    arr = np.array(img).astype(np.float32) / 255.0
    # Normalize (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    return tensor


def _encode_feature_map(fmap: torch.Tensor) -> Dict:
    """Convert a feature map tensor to serializable format."""
    shape = list(fmap.shape)  # [B, C, H, W] or [B, N] etc.

    stats = {
        "min": round(float(fmap.min()), 4),
        "max": round(float(fmap.max()), 4),
        "mean": round(float(fmap.mean()), 4),
        "std": round(float(fmap.std()), 4),
    }

    maps = []
    if fmap.dim() == 4:
        # [B, C, H, W] — take first batch item, up to 16 channels
        fm = fmap[0]  # [C, H, W]
        for c in range(min(fm.shape[0], 16)):
            maps.append(_tensor_to_b64(fm[c]))
    elif fmap.dim() == 2:
        # [B, N] — 1D activation, render as a bar chart image
        fm = fmap[0].unsqueeze(0)  # [1, N]
        maps.append(_tensor_to_b64(fm))
    elif fmap.dim() == 3:
        fm = fmap[0]
        for c in range(min(fm.shape[0], 16)):
            maps.append(_tensor_to_b64(fm[c].unsqueeze(0)))

    return {"maps": maps, "shape": shape, "stats": stats}


def _stats_only(fmap: "torch.Tensor") -> Dict:
    """Return shape + stats dict without encoding the feature map to images."""
    return {
        "shape": list(fmap.shape),
        "stats": {
            "min":  round(float(fmap.min()),  4),
            "max":  round(float(fmap.max()),  4),
            "mean": round(float(fmap.mean()), 4),
            "std":  round(float(fmap.std()),  4),
        },
    }


def _build_fx_edges(
    traced: Any,
    layer_order: list,
    layer_map: dict,
) -> Optional[List[Tuple[str, str]]]:
    """
    Walk a torch.fx symbolic-trace graph and return actual data-flow edges
    between the leaf modules that are tracked in layer_order/layer_map.

    Returns None if no edges can be determined.
    """
    try:
        import torch.fx as fx

        # Map module path → layer_id
        path_to_lid: Dict[str, str] = {
            name: f"layer_{idx}" for idx, name in enumerate(layer_order)
        }

        # Map fx node name → layer_id for every call_module that is a tracked leaf
        fx_to_lid: Dict[str, str] = {}
        for node in traced.graph.nodes:
            if node.op == "call_module" and node.target in path_to_lid:
                fx_to_lid[node.name] = path_to_lid[node.target]

        if not fx_to_lid:
            return None

        def _leaf_preds(node: Any, visited: Optional[set] = None) -> set:
            """BFS/DFS through FX args to find the nearest leaf-module ancestors."""
            if visited is None:
                visited = set()
            result: set = set()
            for arg in node.args:
                if not isinstance(arg, fx.Node):
                    continue
                if id(arg) in visited:
                    continue
                visited.add(id(arg))
                if arg.name in fx_to_lid:
                    result.add(fx_to_lid[arg.name])
                else:
                    result |= _leaf_preds(arg, visited)
            return result

        edges: List[Tuple[str, str]] = []
        for node in traced.graph.nodes:
            if node.op == "call_module" and node.name in fx_to_lid:
                dst = fx_to_lid[node.name]
                for src in _leaf_preds(node):
                    if src != dst:
                        edges.append((src, dst))

        return edges if edges else None
    except Exception:
        return None
