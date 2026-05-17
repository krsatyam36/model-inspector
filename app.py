import io
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .loaders import auto_load, BaseLoader, ModelGraph

app = FastAPI(title="Model Inspector", version="1.1.0")

# Singleton state — one model per server process
_loader: Optional[BaseLoader] = None
_graph: Optional[ModelGraph] = None

# Analysis caches — computed once and reused
_weight_stats: Optional[Dict[str, Any]] = None
_flops_data: Optional[Dict[str, Any]] = None

# Stores the most recent attribution channel scores so /api/weight_path can use them
_last_attribution: Optional[Dict[str, Any]] = None

# Track temp file for uploaded models (kept alive so file-based loaders can re-read)
_current_temp_file: Optional[str] = None


def _loader_capabilities(loader: Any) -> Dict[str, bool]:
    """Return capability flags for a loader."""
    cls = type(loader).__name__
    return {
        "inference_capable": cls in (
            "PyTorchLoader", "ONNXLoader", "TensorFlowLoader",
            "TFLiteLoader", "PaddleLoader",
        ),
        "weight_stats_capable": cls in (
            "PyTorchLoader", "ONNXLoader", "TensorFlowLoader",
            "SafeTensorsLoader", "NumpyLoader", "SKLearnLoader",
        ),
    }

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ------------------------------------------------------------------
# Startup: load model from env var set by CLI
# ------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    global _loader, _graph
    model_path = os.environ.get("MODEL_INSPECTOR_PATH")
    if not model_path:
        print("[model-inspector] No model path set — waiting for drag-and-drop upload.")
        return
    print(f"[model-inspector] Loading: {model_path}")
    _loader = auto_load(model_path)
    _graph = _loader.build_graph()
    print(f"[model-inspector] Ready — {_graph.model_name} ({_graph.framework}), "
          f"{_graph.total_params:,} params")


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text())


@app.get("/api/model")
async def get_model() -> Dict[str, Any]:
    if _graph is None:
        raise HTTPException(503, "Model not loaded yet")

    nodes = []
    for n in _graph.nodes:
        nodes.append({
            "id": n.id,
            "name": n.name,
            "layer_type": n.layer_type,
            "category": n.category,
            "input_shapes": n.input_shapes,
            "output_shapes": n.output_shapes,
            "total_params": n.total_params,
            "trainable_params": n.trainable_params,
            "activation": n.activation,
            "details": n.details,
        })

    caps = _loader_capabilities(_loader)
    return {
        "nodes": nodes,
        "edges": [{"source": s, "target": t} for s, t in _graph.edges],
        "framework": _graph.framework,
        "model_name": _graph.model_name,
        "total_params": _graph.total_params,
        "trainable_params": _graph.trainable_params,
        "model_size_mb": _graph.model_size_mb,
        "input_shape": _graph.input_shape,
        "output_shape": _graph.output_shape,
        "weight_dtype": _graph.weight_dtype,
        **caps,
    }


@app.post("/api/attribution")
async def run_attribution(file: UploadFile = File(...)) -> Dict[str, Any]:
    global _last_attribution

    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")
    contents = await file.read()
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(img)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")
    try:
        attribution = _loader.run_attribution(image_np)
    except NotImplementedError as e:
        raise HTTPException(501, str(e))
    except Exception as e:
        raise HTTPException(500, f"Attribution failed: {e}")

    # Persist for use by /api/weight_path
    _last_attribution = attribution

    return {"attribution": attribution}


@app.post("/api/inference")
async def run_inference(file: UploadFile = File(...)) -> Dict[str, Any]:
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    # Read uploaded image
    contents = await file.read()
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(img)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    try:
        feature_maps = _loader.run_inference(image_np)
    except NotImplementedError as e:
        raise HTTPException(501, str(e))
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    return {"feature_maps": feature_maps}


@app.get("/api/feature_map/{layer_id}")
async def get_feature_map_endpoint(layer_id: str) -> Dict[str, Any]:
    """
    Return base64-encoded feature maps for a single layer.
    Requires /api/inference to have been called first for this session.
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")
    try:
        return _loader.get_feature_map(layer_id)
    except KeyError:
        raise HTTPException(
            404,
            f"No cached feature map for '{layer_id}'. "
            "Call POST /api/inference first.",
        )
    except NotImplementedError:
        raise HTTPException(501, "Feature maps not supported for this loader type")
    except Exception as e:
        raise HTTPException(500, str(e))


# ------------------------------------------------------------------
# Analysis endpoints
# ------------------------------------------------------------------

@app.post("/api/gradcam")
async def run_gradcam(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Compute GradCAM for the last Conv2d layer using the uploaded image.

    Returns heatmap and overlay images (base64 PNG), the target layer name,
    and a plain-English caption describing where the model focused.
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    contents = await file.read()
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(img)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    try:
        from .analysis.gradcam import compute_gradcam
        result = compute_gradcam(_loader, image_np)
    except Exception as e:
        raise HTTPException(500, str(e))

    return result


@app.post("/api/saliency")
async def run_saliency(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Compute vanilla saliency and SmoothGrad maps for the uploaded image.

    Returns two greyscale heatmaps (base64 PNG): plain saliency and SmoothGrad.
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    contents = await file.read()
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(img)
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")

    try:
        from .analysis.saliency import compute_saliency
        result = compute_saliency(_loader, image_np)
    except Exception as e:
        raise HTTPException(500, str(e))

    return result


@app.post("/api/benchmark")
async def run_benchmark_endpoint(
    file: Optional[UploadFile] = File(default=None),
    n_runs: int = 20,
) -> Dict[str, Any]:
    """
    Benchmark model inference latency.

    Optionally accepts an uploaded image; if omitted, a random tensor is used.
    Returns mean/min/max/std latency in ms and throughput in FPS.
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    image_np = None
    if file is not None:
        contents = await file.read()
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(contents)).convert("RGB")
            image_np = np.array(img)
        except Exception as e:
            raise HTTPException(400, f"Could not read image: {e}")

    try:
        from .analysis.benchmark import run_benchmark
        result = run_benchmark(_loader, image_np=image_np, n_runs=n_runs)
    except Exception as e:
        raise HTTPException(500, str(e))

    return result


@app.get("/api/weight_stats")
async def get_weight_stats() -> Dict[str, Any]:
    """
    Return per-layer weight statistics (L1/L2 norm, sparsity, mean, std,
    histogram).  Results are computed once and cached for the lifetime of the
    server process.
    """
    global _weight_stats

    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    if _weight_stats is None:
        try:
            from .analysis.weight_stats import compute_weight_stats
            _weight_stats = compute_weight_stats(_loader)
        except Exception as e:
            raise HTTPException(500, str(e))

    return _weight_stats


@app.get("/api/flops")
async def get_flops() -> Dict[str, Any]:
    """
    Return per-layer FLOPs estimates, memory footprint, and receptive field
    (where applicable).  Results are computed once and cached for the lifetime
    of the server process.
    """
    global _flops_data

    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")
    if _graph is None:
        raise HTTPException(503, "Graph not built yet")

    if _flops_data is None:
        try:
            from .analysis.flops import compute_flops
            _flops_data = compute_flops(_loader, _graph)
        except Exception as e:
            raise HTTPException(500, str(e))

    return _flops_data


@app.get("/api/weight_path")
async def get_weight_path() -> Dict[str, Any]:
    """
    Return the top connection paths between consecutive weighted layers,
    scored using the most recently computed attribution scores.

    Call /api/attribution first; otherwise returns an empty connections list.
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    try:
        connections = _loader.get_weight_connections(_last_attribution or {})
    except Exception as e:
        raise HTTPException(500, str(e))

    return {"connections": connections}


@app.post("/api/upload_model")
async def upload_model(file: UploadFile = File(...)) -> Dict[str, Any]:
    global _loader, _graph, _weight_stats, _flops_data, _last_attribution, _current_temp_file
    suffix = Path(file.filename or 'model').suffix or '.pt'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    try:
        new_loader = auto_load(tmp_path)
        new_graph  = new_loader.build_graph()
        # Use the original filename as the model name, not the temp file stem
        original_stem = Path(file.filename or tmp_path).stem
        new_graph.model_name = original_stem
        # Delete previous temp file (if any) before replacing the loader
        if _current_temp_file and os.path.exists(_current_temp_file):
            try: os.unlink(_current_temp_file)
            except: pass
        _current_temp_file = tmp_path   # keep alive so file-based loaders can re-read
        _loader    = new_loader
        _graph     = new_graph
        _weight_stats    = None
        _flops_data      = None
        _last_attribution = None
        if hasattr(new_loader, '_inference_arrays'):
            new_loader._inference_arrays = {}
        print(f"[model-inspector] Swapped to {new_graph.model_name} ({new_graph.framework})")
        nodes = []
        for n in new_graph.nodes:
            nodes.append({
                "id": n.id,
                "name": n.name,
                "layer_type": n.layer_type,
                "category": n.category,
                "input_shapes": n.input_shapes,
                "output_shapes": n.output_shapes,
                "total_params": n.total_params,
                "trainable_params": n.trainable_params,
                "activation": n.activation,
                "details": n.details,
            })
        caps = _loader_capabilities(new_loader)
        return {
            "model_name":       new_graph.model_name,
            "framework":        new_graph.framework,
            "total_params":     new_graph.total_params,
            "trainable_params": new_graph.trainable_params,
            "model_size_mb":    new_graph.model_size_mb,
            "weight_dtype":     new_graph.weight_dtype,
            "nodes":            nodes,
            "edges":            [{"source": s, "target": t} for s, t in new_graph.edges],
            **caps,
        }
    except Exception as e:
        try: os.unlink(tmp_path)
        except: pass
        raise HTTPException(500, f"Failed to load model: {e}")


@app.get("/api/math_function")
async def get_math_function() -> Dict[str, Any]:
    if _graph is None:
        raise HTTPException(503, "Model not loaded")

    TEMPLATES = {
        "Conv2d":            "h = W[{oc}×{ic}×{kH}×{kW}] ⊛ x  +  b[{oc}]",
        "Conv1d":            "h = W[{oc}×{ic}×{kW}] ⊛ x  +  b[{oc}]",
        "Conv3d":            "h = W[{oc}×{ic}×kD×kH×kW] ⊛ x  +  b[{oc}]",
        "ConvTranspose2d":   "h = W[{ic}×{oc}×{kH}×{kW}] ⊛ᵀ x  +  b[{oc}]",
        "Linear":            "h = W[{oc}×{ic}] · x  +  b[{oc}]",
        "BatchNorm2d":       "h = γ · (x − μ) / √(σ²+ε)  +  β   [ε={eps}]",
        "BatchNorm1d":       "h = γ · (x − μ) / √(σ²+ε)  +  β   [ε={eps}]",
        "LayerNorm":         "h = γ · (x − μ) / √(σ²+ε)  +  β",
        "GroupNorm":         "h = γ · (x − μ) / √(σ²+ε)  +  β   [groups={groups}]",
        "ReLU":              "h = max(0, x)",
        "LeakyReLU":         "h = x if x≥0 else {slope}·x",
        "SiLU":              "h = x · σ(x)   [Swish]",
        "GELU":              "h = x · Φ(x)   [Gaussian CDF]",
        "Sigmoid":           "h = 1 / (1 + e^(−x))",
        "Tanh":              "h = (e^x − e^(−x)) / (e^x + e^(−x))",
        "Softmax":           "h_i = e^(x_i) / Σ_j e^(x_j)",
        "MaxPool2d":         "h = max over {kH}×{kW} window",
        "AvgPool2d":         "h = (1/{kH}·{kW}) Σ_{kH}×{kW} x",
        "AdaptiveAvgPool2d": "h = avg-pool → output {out}",
        "Dropout":           "h = x · Bernoulli(p={p}) / (1−{p})  [training only]",
        "Upsample":          "h = upsample(x, scale={scale}, mode={mode})",
        "Embedding":         "h = E[index]   [vocab={vocab}, dim={dim}]",
        "MultiheadAttention":"h = softmax(QKᵀ/√d_k)·V   [heads={heads}, d_model={embed}]",
        "LSTM":              "h_t = o_t ⊙ tanh(c_t)  [hidden={hidden}]",
        "GRU":               "h_t = (1−z_t)⊙h_{t−1} + z_t⊙n_t  [hidden={hidden}]",
    }

    layers = []
    for node in _graph.nodes:
        d = node.details or {}
        tmpl = TEMPLATES.get(node.layer_type, "h = f(x)")
        expr = tmpl.format(
            oc=d.get("out_channels") or d.get("out_features") or "?",
            ic=d.get("in_channels") or d.get("in_features") or "?",
            kH=d.get("kernel_size", [1, 1])[0] if isinstance(d.get("kernel_size"), list) else d.get("kernel_size", 1),
            kW=d.get("kernel_size", [1, 1])[-1] if isinstance(d.get("kernel_size"), list) else d.get("kernel_size", 1),
            eps=d.get("eps", 1e-5),
            groups=d.get("num_groups", 1),
            slope=d.get("negative_slope", 0.01),
            out=d.get("output_size", "?"),
            scale=d.get("scale_factor", "?"),
            mode=d.get("mode", "nearest"),
            vocab=d.get("num_embeddings", "?"),
            dim=d.get("embedding_dim", "?"),
            heads=d.get("num_heads", "?"),
            embed=d.get("embed_dim", "?"),
            hidden=d.get("hidden_size", "?"),
            p=d.get("p", 0.5),
        )
        in_shape  = node.input_shapes[0]  if node.input_shapes  else []
        out_shape = node.output_shapes[0] if node.output_shapes else []
        layers.append({
            "id":       node.id,
            "name":     node.name,
            "type":     node.layer_type,
            "expr":     expr,
            "in_shape": in_shape,
            "out_shape":out_shape,
            "params":   node.total_params,
        })

    return {"layers": layers, "model": _graph.model_name}


@app.get("/api/dtype_info")
async def get_dtype_info() -> Dict[str, Any]:
    """
    Detailed weight/compute precision analysis.

    Returns dominant dtype, quantization status, mixed-precision detection,
    per-dtype element counts and percentages, effective memory size, and
    per-layer dtype breakdown (PyTorch models only).
    """
    if _loader is None:
        raise HTTPException(503, "Model not loaded yet")

    try:
        from .analysis.dtype_info import compute_dtype_info
        return compute_dtype_info(_loader)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/model_card")
async def get_model_card() -> Dict[str, Any]:
    """
    Comprehensive model summary card for AI/ML engineers.

    Aggregates architecture stats, parameter breakdown, precision info,
    compute estimates (if already fetched), and actionable recommendations.
    """
    if _loader is None or _graph is None:
        raise HTTPException(503, "Model not loaded yet")

    # ── Architecture breakdown ───────────────────────────────────────
    cat_counts: Dict[str, int] = {}
    cat_params: Dict[str, int] = {}
    for n in _graph.nodes:
        cat_counts[n.category] = cat_counts.get(n.category, 0) + 1
        cat_params[n.category] = cat_params.get(n.category, 0) + n.total_params

    # ── Precision info ───────────────────────────────────────────────
    try:
        from .analysis.dtype_info import compute_dtype_info
        dtype_info = compute_dtype_info(_loader)
    except Exception:
        dtype_info = {"dominant_dtype": _graph.weight_dtype}

    # ── Depth & width heuristics ─────────────────────────────────────
    conv_layers   = [n for n in _graph.nodes if n.category == "conv"]
    linear_layers = [n for n in _graph.nodes if n.category == "linear"]
    total_depth   = len(_graph.nodes)

    max_channels = 0
    for n in conv_layers:
        ch = n.details.get("out_channels", 0) or 0
        if ch > max_channels:
            max_channels = int(ch)

    # ── Use cached analysis data if available ────────────────────────
    total_flops = _flops_data.get("total_flops") if _flops_data else None

    overall_sparsity = None
    if _weight_stats:
        sparsities = [v["sparsity"] for v in _weight_stats.values() if "sparsity" in v]
        if sparsities:
            overall_sparsity = round(sum(sparsities) / len(sparsities), 4)

    # ── Recommendations ──────────────────────────────────────────────
    recommendations = []
    if overall_sparsity is not None and overall_sparsity > 0.4:
        recommendations.append(
            f"High weight sparsity ({overall_sparsity*100:.1f}%) — "
            "structured pruning could reduce parameters without significant accuracy loss."
        )
    dom = dtype_info.get("dominant_dtype", "float32")
    if dom == "float32" and not dtype_info.get("is_quantized"):
        recommendations.append(
            "Model is fp32. INT8 post-training quantization (PTQ) could achieve "
            "~4× size reduction and 2-4× speedup on CPU/edge devices."
        )
        recommendations.append(
            "For GPU training/inference consider fp16 or bf16 AMP — "
            "typically 1.5-2× faster with minimal accuracy impact."
        )
    if total_flops is not None and _graph.total_params > 0:
        flop_per_param = total_flops / _graph.total_params
        if flop_per_param < 2:
            recommendations.append(
                "Low FLOPs/param ratio — model may be parameter-heavy relative to compute. "
                "Consider knowledge distillation to a smaller architecture."
            )

    # ── Size projections at different precisions ─────────────────────
    _DTYPE_BYTES = {"float64": 8, "float32": 4, "bfloat16": 2,
                    "float16": 2, "int8": 1, "uint8": 1}
    size_projections = {
        dtype: round(_graph.total_params * b / 1024 ** 2, 1)
        for dtype, b in _DTYPE_BYTES.items()
    }

    return {
        "model_name":             _graph.model_name,
        "framework":              _graph.framework,
        "total_params":           _graph.total_params,
        "trainable_params":       _graph.trainable_params,
        "non_trainable_params":   _graph.total_params - _graph.trainable_params,
        "model_size_mb":          _graph.model_size_mb,
        "input_shape":            _graph.input_shape,
        "output_shape":           _graph.output_shape,
        "total_layers":           total_depth,
        "conv_layers":            len(conv_layers),
        "linear_layers":          len(linear_layers),
        "max_channels":           max_channels,
        "category_counts":        cat_counts,
        "category_params":        cat_params,
        "weight_dtype":           _graph.weight_dtype,
        "dtype_info":             dtype_info,
        "total_flops":            total_flops,
        "overall_sparsity":       overall_sparsity,
        "size_at_precision_mb":   size_projections,
        "recommendations":        recommendations,
    }


# ════════════════════════════════════════════════════════════════════════════
# Multi-model comparison
# ════════════════════════════════════════════════════════════════════════════

_compare_slots: Dict[str, Dict[str, Any]] = {}
_compare_counter: int = 0


def _build_slot_card(
    loader: Any,
    graph: ModelGraph,
    ws_data: Optional[Dict] = None,
    flops_d: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Build a model-card dict suitable for comparison from a loaded model."""
    cat_counts: Dict[str, int] = {}
    cat_params: Dict[str, int] = {}
    for n in graph.nodes:
        cat_counts[n.category] = cat_counts.get(n.category, 0) + 1
        cat_params[n.category] = cat_params.get(n.category, 0) + n.total_params

    conv_nodes   = [n for n in graph.nodes if n.category == "conv"]
    linear_nodes = [n for n in graph.nodes if n.category == "linear"]
    max_ch = max(
        (int(n.details.get("out_channels", 0) or 0) for n in conv_nodes),
        default=0,
    )

    try:
        from .analysis.dtype_info import compute_dtype_info
        di = compute_dtype_info(loader)
    except Exception:
        di = {"dominant_dtype": graph.weight_dtype}

    total_flops = flops_d.get("total_flops") if flops_d else None
    sparsity = None
    if ws_data:
        sp = [v["sparsity"] for v in ws_data.values() if "sparsity" in v]
        if sp:
            sparsity = round(sum(sp) / len(sp), 4)

    return {
        "model_name":       graph.model_name,
        "framework":        graph.framework,
        "total_params":     graph.total_params,
        "trainable_params": graph.trainable_params,
        "model_size_mb":    graph.model_size_mb,
        "input_shape":      graph.input_shape,
        "output_shape":     graph.output_shape,
        "weight_dtype":     graph.weight_dtype,
        "total_layers":     len(graph.nodes),
        "conv_layers":      len(conv_nodes),
        "linear_layers":    len(linear_nodes),
        "max_channels":     max_ch,
        "category_counts":  cat_counts,
        "category_params":  cat_params,
        "dtype_info":       di,
        "total_flops":      total_flops,
        "overall_sparsity": sparsity,
    }


@app.get("/api/compare/slots")
async def compare_get_slots() -> Dict[str, Any]:
    """List all models currently loaded for comparison."""
    out = {}
    for sid, slot in _compare_slots.items():
        c = slot["model_card"]
        out[sid] = {
            "model_name":    c["model_name"],
            "framework":     c["framework"],
            "total_params":  c["total_params"],
            "model_size_mb": c["model_size_mb"],
        }
    return {"slots": out, "count": len(_compare_slots)}


@app.post("/api/compare/slots/primary")
async def compare_add_primary() -> Dict[str, Any]:
    """Snapshot the currently loaded primary model into a new comparison slot."""
    global _compare_counter
    if _loader is None or _graph is None:
        raise HTTPException(503, "No primary model loaded yet.")
    slot_id = f"slot_{_compare_counter}"
    _compare_counter += 1
    card = _build_slot_card(_loader, _graph, _weight_stats, _flops_data)
    _compare_slots[slot_id] = {"loader": _loader, "graph": _graph, "model_card": card}
    return {"slot_id": slot_id, **card}


@app.post("/api/compare/slots/upload")
async def compare_upload_slot(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a model file and add it as a new comparison slot."""
    global _compare_counter
    suffix = Path(file.filename or "model").suffix or ".pt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        ldr = auto_load(tmp_path)
        g   = ldr.build_graph()
        g.model_name = Path(file.filename or tmp_path).stem
        card = _build_slot_card(ldr, g)
        slot_id = f"slot_{_compare_counter}"
        _compare_counter += 1
        # Keep temp file alive; store path on slot so it can be cleaned up on delete
        _compare_slots[slot_id] = {"loader": ldr, "graph": g, "model_card": card, "_tmp": tmp_path}
        return {"slot_id": slot_id, **card}
    except Exception as e:
        try: os.unlink(tmp_path)
        except: pass
        raise HTTPException(500, f"Failed to load model: {e}")


@app.delete("/api/compare/slots/{slot_id}")
async def compare_remove_slot(slot_id: str) -> Dict[str, Any]:
    if slot_id not in _compare_slots:
        raise HTTPException(404, f"Slot '{slot_id}' not found")
    slot = _compare_slots.pop(slot_id)
    tmp = slot.get("_tmp")
    if tmp and os.path.exists(tmp):
        try: os.unlink(tmp)
        except: pass
    return {"removed": slot_id, "remaining": list(_compare_slots.keys())}


_DIFF_METRICS: List[Dict[str, Any]] = [
    {"name": "Framework",           "key": "framework",         "fmt": "text",    "lower": None},
    {"name": "Parameters",          "key": "total_params",      "fmt": "number",  "lower": True},
    {"name": "Trainable Params",    "key": "trainable_params",  "fmt": "number",  "lower": True},
    {"name": "Model Size (MB)",     "key": "model_size_mb",     "fmt": "decimal", "lower": True},
    {"name": "Total Layers",        "key": "total_layers",      "fmt": "int",     "lower": None},
    {"name": "Conv Layers",         "key": "conv_layers",       "fmt": "int",     "lower": None},
    {"name": "Linear Layers",       "key": "linear_layers",     "fmt": "int",     "lower": None},
    {"name": "Max Channels",        "key": "max_channels",      "fmt": "int",     "lower": None},
    {"name": "Weight Dtype",        "key": "weight_dtype",      "fmt": "text",    "lower": None},
    {"name": "Quantized",           "key": "_is_quantized",     "fmt": "bool",    "lower": None},
    {"name": "Mixed Precision",     "key": "_mixed",            "fmt": "bool",    "lower": None},
    {"name": "FLOPs (estimated)",   "key": "total_flops",       "fmt": "flops",   "lower": True},
    {"name": "Avg Weight Sparsity", "key": "overall_sparsity",  "fmt": "pct",     "lower": None},
    {"name": "Eff. Weight Mem (MB)","key": "_eff_mb",           "fmt": "decimal", "lower": True},
]


@app.get("/api/compare/diff")
async def compare_diff() -> Dict[str, Any]:
    """Return all slot model-cards plus a pre-computed metrics comparison matrix."""
    if not _compare_slots:
        raise HTTPException(400, "No models loaded for comparison.")

    slots_out: Dict[str, Any] = {}
    for sid, slot in _compare_slots.items():
        c  = dict(slot["model_card"])
        di = c.get("dtype_info", {})
        c["_is_quantized"] = di.get("is_quantized", False)
        c["_mixed"]        = di.get("has_mixed_precision", False)
        c["_eff_mb"]       = di.get("effective_size_mb", c["model_size_mb"])
        slots_out[sid] = c

    metrics_out = []
    for m in _DIFF_METRICS:
        key = m["key"]
        values = {sid: card.get(key) for sid, card in slots_out.items()}
        winner = None
        if m["lower"] is True:
            nums = {k: v for k, v in values.items() if isinstance(v, (int, float))}
            if len(nums) >= 2:
                winner = min(nums, key=nums.__getitem__)
        elif m["lower"] is False:
            nums = {k: v for k, v in values.items() if isinstance(v, (int, float))}
            if len(nums) >= 2:
                winner = max(nums, key=nums.__getitem__)
        metrics_out.append({"name": m["name"], "key": key, "fmt": m["fmt"],
                             "values": values, "winner": winner})

    return {
        "slots":    slots_out,
        "slot_ids": list(_compare_slots.keys()),
        "metrics":  metrics_out,
    }


@app.post("/api/compare/ai")
async def compare_ai() -> Dict[str, Any]:
    """
    Generate an offline deep-dive comparison report using built-in rule-based analysis.
    No API key, no network calls — runs entirely on this machine.
    """
    if not _compare_slots:
        raise HTTPException(400, "Add models to the comparison panel first.")
    try:
        from .analysis.compare_engine import generate_report
        slots_cards = {sid: slot["model_card"] for sid, slot in _compare_slots.items()}
        report = generate_report(slots_cards)
        return {"report": report}
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")
