"""
compare_engine.py — Offline rule-based model comparison analysis.

No API keys, no network calls.  Pure Python logic that turns ModelCard dicts
into a structured, opinionated markdown report.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Architecture detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_arch(card: Dict[str, Any]) -> str:
    """Infer the model family from layer-type distribution."""
    cc = card.get("category_counts", {})
    total = max(card.get("total_layers", 1), 1)
    fw    = (card.get("framework", "") or "").lower()

    conv_r   = cc.get("conv",   0) / total
    linear_r = cc.get("linear", 0) / total
    norm_r   = cc.get("norm",   0) / total

    # GGUF / SafeTensors → LLM weights
    if "gguf" in fw or "safetensors" in fw:
        return "Large Language Model (weights-only)"
    if "ncnn" in fw or "tflite" in fw:
        return "Mobile-Optimised Neural Network"
    if "sklearn" in fw or "scikit" in fw:
        return "Classical ML / Ensemble Model"
    if "openvino" in fw:
        return "OpenVINO Inference Model"

    if conv_r > 0.3:
        if linear_r < 0.05:
            return "Deep Convolutional Network (CNN)"
        return "Convolutional Network with Classifier Head (CNN+MLP)"
    if linear_r > 0.4 and norm_r > 0.1:
        return "Transformer / Attention-based Model"
    if linear_r > 0.5:
        return "Fully-Connected / MLP Network"
    if conv_r > 0.1 and linear_r > 0.1:
        return "Hybrid Convolutional-Linear Network"
    return "Neural Network (mixed architecture)"


# ─────────────────────────────────────────────────────────────────────────────
# Scale labels
# ─────────────────────────────────────────────────────────────────────────────

def _scale_label(params: int) -> str:
    if params < 1_000_000:     return "tiny (<1 M)"
    if params < 10_000_000:    return "small (1–10 M)"
    if params < 50_000_000:    return "medium (10–50 M)"
    if params < 200_000_000:   return "large (50–200 M)"
    if params < 1_000_000_000: return "very large (200 M–1 B)"
    return "massive (>1 B)"


def _size_label(mb: float) -> str:
    if mb < 5:   return "ultra-compact (<5 MB)"
    if mb < 25:  return "compact (5–25 MB)"
    if mb < 100: return "medium (25–100 MB)"
    if mb < 500: return "large (100–500 MB)"
    return "very large (>500 MB)"


# ─────────────────────────────────────────────────────────────────────────────
# Deployment scoring  (0–100)
# ─────────────────────────────────────────────────────────────────────────────

def _edge_score(card: Dict[str, Any]) -> int:
    """Higher = more suitable for edge/mobile deployment."""
    score = 80
    mb     = card.get("model_size_mb", 0) or 0
    params = card.get("total_params",  0) or 0
    fw     = (card.get("framework", "") or "").lower()
    di     = card.get("dtype_info", {})
    quant  = di.get("is_quantized", False)
    dtype  = (card.get("weight_dtype") or "float32").lower()

    score -= min(50, int(mb / 2))            # -1 per 2 MB (cap at -50)
    score -= min(20, int(params / 5_000_000))# -1 per 5 M params (cap at -20)
    if quant or dtype in ("int8", "uint8"):
        score += 20
    if "tflite" in fw or "ncnn" in fw:
        score += 15
    if dtype in ("float16", "bfloat16"):
        score += 8
    if "gguf" in fw:
        score -= 10    # needs runtime like llama.cpp
    return max(0, min(100, score))


def _server_score(card: Dict[str, Any]) -> int:
    """Higher = more suitable for high-accuracy server deployment."""
    score = 55
    mb     = card.get("model_size_mb", 0) or 0
    params = card.get("total_params",  0) or 0
    di     = card.get("dtype_info", {})
    quant  = di.get("is_quantized", False)

    score += min(25, int(params / 10_000_000))  # bigger = more capable (proxy)
    score += min(10, int(mb / 20))
    if quant:
        score -= 5   # quantization can reduce accuracy
    return max(0, min(100, score))


def _mobile_score(card: Dict[str, Any]) -> int:
    score = 70
    mb    = card.get("model_size_mb", 0) or 0
    fw    = (card.get("framework", "") or "").lower()
    di    = card.get("dtype_info", {})

    score -= min(40, int(mb / 1.5))
    if di.get("is_quantized"):
        score += 20
    if "tflite" in fw:
        score += 20
    if "coreml" in fw:
        score += 15
    if "ncnn" in fw:
        score += 15
    return max(0, min(100, score))


def _score_bar(score: int) -> str:
    filled = round(score / 10)
    return "█" * filled + "░" * (10 - filled) + f"  {score}/100"


# ─────────────────────────────────────────────────────────────────────────────
# Optimization tips
# ─────────────────────────────────────────────────────────────────────────────

def _optimization_tips(card: Dict[str, Any]) -> List[str]:
    tips: List[str] = []
    di      = card.get("dtype_info", {}) or {}
    dtype   = (card.get("weight_dtype") or "float32").lower()
    mb      = card.get("model_size_mb", 0) or 0
    params  = card.get("total_params",  0) or 0
    spars   = card.get("overall_sparsity")
    fw      = (card.get("framework", "") or "").lower()
    quant   = di.get("is_quantized", False)

    if not quant and dtype == "float32":
        est_int8_mb = round(mb * 0.25, 1)
        tips.append(
            f"**INT8 Post-Training Quantization**: Convert to INT8 using "
            f"`torch.quantization` or ONNX Runtime quantizer. Expected size: "
            f"~{est_int8_mb} MB (~4× reduction), 1.5–3× CPU speedup, typically "
            f"<1% accuracy drop on well-trained models."
        )
    if not quant and dtype == "float32" and params > 5_000_000:
        tips.append(
            "**FP16 / BF16 Conversion**: Export with `model.half()` (PyTorch) or "
            "set `--fp16` during ONNX export. Halves memory footprint with negligible "
            "accuracy loss on modern GPUs; ideal for inference on CUDA devices."
        )
    if spars is not None and spars > 0.3:
        tips.append(
            f"**Structured Pruning**: Weight sparsity is {spars*100:.1f}% — many near-zero "
            "weights exist. Apply `torch.nn.utils.prune` or use SparseGPT / Wanda. "
            "Potential for 20–40% parameter reduction without retraining."
        )
    if mb > 50 and "torch" in fw:
        tips.append(
            "**TorchScript / ONNX Export**: Trace or script the model to remove Python "
            "overhead. ONNX export enables hardware-specific optimisations "
            "(TensorRT, OpenVINO, CoreML) and cross-platform deployment."
        )
    if "torch" in fw and mb > 100:
        tips.append(
            "**Knowledge Distillation**: Train a smaller student model to mimic this "
            "model's outputs. Typically achieves 60–80% of accuracy with 5–10× fewer "
            "parameters. Requires a labelled dataset or unlabelled data for self-distillation."
        )
    if "tflite" not in fw and "ncnn" not in fw and mb < 20:
        tips.append(
            "**Mobile Export**: Model size is compatible with mobile deployment. "
            "Consider exporting to TFLite (Android/iOS), CoreML (iOS/macOS), or NCNN "
            "(Android/embedded) for hardware-accelerated inference."
        )
    if not tips:
        tips.append(
            "Model appears well-optimised for its format. "
            "Profile on target hardware to identify runtime bottlenecks."
        )
    return tips


# ─────────────────────────────────────────────────────────────────────────────
# Pairwise comparison insights
# ─────────────────────────────────────────────────────────────────────────────

def _pairwise_insights(cards: List[Tuple[str, Dict[str, Any]]]) -> List[str]:
    """Generate bullet-point insights comparing every pair of models."""
    insights: List[str] = []
    n = len(cards)
    for i in range(n):
        for j in range(i + 1, n):
            na, ca = cards[i]
            nb, cb = cards[j]
            pa = ca.get("total_params", 0) or 0
            pb = cb.get("total_params", 0) or 0
            sa = ca.get("model_size_mb", 0) or 0
            sb = cb.get("model_size_mb", 0) or 0
            la = ca.get("total_layers", 0) or 0
            lb = cb.get("total_layers", 0) or 0

            if pa and pb and pa != pb:
                ratio = max(pa, pb) / max(min(pa, pb), 1)
                bigger  = ca.get("model_name", na) if pa > pb else cb.get("model_name", nb)
                smaller = cb.get("model_name", nb) if pa > pb else ca.get("model_name", na)
                insights.append(
                    f"**{bigger}** has **{ratio:.1f}×** more parameters than **{smaller}** "
                    f"({max(pa,pb)/1e6:.1f} M vs {min(pa,pb)/1e6:.1f} M)."
                )
            if sa and sb and abs(sa - sb) > 0.5:
                ratio = max(sa, sb) / max(min(sa, sb), 0.01)
                bigger  = ca.get("model_name", na) if sa > sb else cb.get("model_name", nb)
                smaller = cb.get("model_name", nb) if sa > sb else ca.get("model_name", na)
                insights.append(
                    f"**{bigger}** is **{ratio:.1f}×** larger on disk than **{smaller}** "
                    f"({max(sa,sb):.1f} MB vs {min(sa,sb):.1f} MB)."
                )
            if la and lb and la != lb:
                deeper_name   = ca.get("model_name", na) if la > lb else cb.get("model_name", nb)
                shallower_name= cb.get("model_name", nb) if la > lb else ca.get("model_name", na)
                deeper_l      = max(la, lb)
                shallower_l   = min(la, lb)
                insights.append(
                    f"**{deeper_name}** is deeper ({deeper_l} layers vs {shallower_l}) — "
                    "greater representational capacity but higher latency per sample."
                )

            # Dtype comparison
            da = (ca.get("weight_dtype") or "float32").lower()
            db = (cb.get("weight_dtype") or "float32").lower()
            if da != db:
                insights.append(
                    f"Precision mismatch: **{na}** uses `{da}` while **{nb}** uses `{db}`. "
                    "Mixing precisions in a pipeline can cause implicit casts and throughput loss."
                )

            # Quantisation comparison
            qa = ca.get("dtype_info", {}).get("is_quantized", False)
            qb = cb.get("dtype_info", {}).get("is_quantized", False)
            if qa != qb:
                quant_m  = na if qa else nb
                float_m  = nb if qa else na
                insights.append(
                    f"**{quant_m}** is already quantised; **{float_m}** is in full precision. "
                    "For apples-to-apples accuracy comparison, quantise both or compare in fp32."
                )
    return insights


# ─────────────────────────────────────────────────────────────────────────────
# Main report generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(slots: Dict[str, Dict[str, Any]]) -> str:
    """
    Generate a full markdown comparison report from comparison slot model-cards.
    Returns a markdown string.
    """
    if not slots:
        return "_No models loaded for comparison._"

    ordered: List[Tuple[str, Dict]] = list(slots.items())
    names   = [c.get("model_name", sid) for sid, c in ordered]

    lines: List[str] = []
    _h = lines.append   # shorthand

    _h("# Model Comparison Report")
    _h(f"*{len(ordered)} model{'s' if len(ordered) > 1 else ''} analysed · Model Inspector v1.1.0*")
    _h("")
    _h("---")
    _h("")

    # ── 1. Architecture Overview ────────────────────────────────────────────
    _h("## 1. Architecture Overview")
    _h("")
    for sid, card in ordered:
        name  = card.get("model_name", sid)
        arch  = _detect_arch(card)
        fw    = card.get("framework", "Unknown")
        total = card.get("total_layers", 0)
        cc    = card.get("category_counts", {})
        conv  = cc.get("conv",   0)
        lin   = cc.get("linear", 0)
        norm  = cc.get("norm",   0)
        act   = cc.get("activation", 0)

        _h(f"### {name}  `{fw}`")
        _h(f"- **Architecture family**: {arch}")
        _h(f"- **Depth**: {total} layers "
           f"(conv={conv}, linear={lin}, norm={norm}, activation={act}, "
           f"pool={cc.get('pool',0)}, merge={cc.get('merge',0)}, "
           f"other={cc.get('other',0)})")
        _h(f"- **Scale**: {_scale_label(card.get('total_params', 0) or 0)}")
        _h(f"- **Disk footprint**: {_size_label(card.get('model_size_mb', 0) or 0)}")
        inp = card.get("input_shape")
        out = card.get("output_shape")
        if inp:
            _h(f"- **Data flow**: `{inp}` → `{out}`")
        _h("")

    # ── 2. Scale & Parameter Efficiency ────────────────────────────────────
    _h("## 2. Scale & Parameter Efficiency")
    _h("")
    rows = [("Model", "Parameters", "Trainable", "Size (MB)", "Params/MB")]
    for sid, card in ordered:
        p  = card.get("total_params", 0) or 0
        tp = card.get("trainable_params", 0) or 0
        mb = card.get("model_size_mb", 0) or 0
        density = f"{p/mb:.0f}" if mb else "—"
        rows.append((
            card.get("model_name", sid),
            f"{p/1e6:.2f} M",
            f"{tp/1e6:.2f} M" if tp else "0 (frozen)",
            f"{mb:.2f}",
            density,
        ))
    _h(_md_table(rows))
    _h("")

    if len(ordered) > 1:
        insights = _pairwise_insights(ordered)
        if insights:
            for ins in insights:
                _h(f"- {ins}")
            _h("")

    # ── 3. Compute Profile ──────────────────────────────────────────────────
    has_flops = any(c.get("total_flops") for _, c in ordered)
    _h("## 3. Compute Profile")
    _h("")
    if has_flops:
        rows2 = [("Model", "Total FLOPs", "FLOPs/Param", "FLOPs/MB")]
        for sid, card in ordered:
            fl = card.get("total_flops")
            p  = card.get("total_params", 0) or 1
            mb = card.get("model_size_mb", 0) or 1
            rows2.append((
                card.get("model_name", sid),
                _fmt_flops(fl) if fl else "—",
                f"{fl/p:.1f}" if fl else "—",
                f"{fl/mb/1e6:.1f} M" if fl else "—",
            ))
        _h(_md_table(rows2))
        _h("")
    else:
        _h("> FLOPs data not available. Run **Fetch FLOPs** from the main view "
           "before opening comparison to populate this section.")
        _h("")
    # Depth vs width
    for sid, card in ordered:
        name  = card.get("model_name", sid)
        total = card.get("total_layers", 0)
        ch    = card.get("max_channels", 0)
        if total:
            ratio = ch / total if total else 0
            _h(f"- **{name}**: {total} layers, max {ch} channels "
               f"({'wide and shallow' if ratio > 8 else 'deep and narrow' if ratio < 2 else 'balanced depth/width'})")
    _h("")

    # ── 4. Precision & Memory ───────────────────────────────────────────────
    _h("## 4. Precision & Memory Footprint")
    _h("")
    rows3 = [("Model", "Dtype", "Quantized", "Mixed Prec.", "Eff. Weight Mem")]
    for sid, card in ordered:
        di  = card.get("dtype_info", {}) or {}
        eff = di.get("effective_size_mb", card.get("model_size_mb", 0) or 0)
        rows3.append((
            card.get("model_name", sid),
            card.get("weight_dtype", "?"),
            "✓ Yes" if di.get("is_quantized") else "✗ No",
            "✓ Yes" if di.get("has_mixed_precision") else "✗ No",
            f"{eff:.2f} MB",
        ))
    _h(_md_table(rows3))
    _h("")

    for sid, card in ordered:
        name  = card.get("model_name", sid)
        dtype = (card.get("weight_dtype") or "float32").lower()
        di    = card.get("dtype_info", {}) or {}
        quant = di.get("is_quantized", False)
        note  = di.get("quantization_note", "")

        if quant:
            _h(f"- **{name}** is quantised — reduced precision trades some accuracy for "
               "significant speed and memory gains.")
        elif dtype == "float16":
            _h(f"- **{name}** uses FP16 — good GPU memory efficiency, "
               "suitable for inference on modern CUDA/MPS hardware.")
        elif dtype == "bfloat16":
            _h(f"- **{name}** uses BF16 — optimal for Ampere/TPU hardware, "
               "near-FP32 accuracy with half the memory.")
        elif dtype == "float32":
            _h(f"- **{name}** uses FP32 — maximum numerical precision but "
               "4× the memory of FP8 / 2× the memory of FP16.")
        if note:
            _h(f"  *{note}*")
    _h("")

    # ── 5. Deployment Suitability ───────────────────────────────────────────
    _h("## 5. Deployment Suitability")
    _h("")
    scenarios = [
        ("Edge / Embedded", _edge_score),
        ("Mobile App",      _mobile_score),
        ("Server / Cloud",  _server_score),
    ]
    hdr = ["Scenario"] + [c.get("model_name", s) for s, c in ordered]
    rows4 = [hdr]
    for scenario_name, score_fn in scenarios:
        row = [scenario_name]
        scores = [(score_fn(c), c.get("model_name", s)) for s, c in ordered]
        best_score = max(sc for sc, _ in scores)
        for sc, _ in scores:
            marker = " 🏆" if sc == best_score and len(ordered) > 1 else ""
            row.append(_score_bar(sc) + marker)
        rows4.append(row)
    _h(_md_table(rows4))
    _h("")

    # Real-time inference rule
    for sid, card in ordered:
        name  = card.get("model_name", sid)
        fw    = (card.get("framework", "") or "").lower()
        mb    = card.get("model_size_mb", 0) or 0
        fl    = card.get("total_flops")
        if fl and fl < 1e9:
            _h(f"- **{name}**: Low FLOPs ({_fmt_flops(fl)}) — real-time capable on CPU.")
        elif fl and fl > 50e9:
            _h(f"- **{name}**: High FLOPs ({_fmt_flops(fl)}) — GPU recommended for real-time inference.")
        if mb < 5:
            _h(f"- **{name}**: Ultra-compact ({mb:.1f} MB) — suitable for microcontroller / WASM deployment.")
    _h("")

    # ── 6. Optimization Roadmap ─────────────────────────────────────────────
    _h("## 6. Optimization Roadmap")
    _h("")
    for sid, card in ordered:
        name = card.get("model_name", sid)
        _h(f"### {name}")
        tips = _optimization_tips(card)
        for tip in tips:
            _h(f"1. {tip}")
        _h("")

    # ── 7. Verdict ──────────────────────────────────────────────────────────
    _h("## 7. Verdict")
    _h("")

    if len(ordered) == 1:
        sid, card = ordered[0]
        name   = card.get("model_name", sid)
        arch   = _detect_arch(card)
        e_sc   = _edge_score(card)
        s_sc   = _server_score(card)
        tips   = _optimization_tips(card)

        _h(f"**{name}** is a {arch.lower()}. "
           f"It scores **{e_sc}/100** for edge deployment and **{s_sc}/100** for server deployment.")
        _h("")
        _h(f"Key recommendation: {tips[0]}" if tips else "")
    else:
        # Multi-model verdict
        edge_winner   = max(ordered, key=lambda x: _edge_score(x[1]))
        server_winner = max(ordered, key=lambda x: _server_score(x[1]))
        mobile_winner = max(ordered, key=lambda x: _mobile_score(x[1]))
        smallest      = min(ordered, key=lambda x: x[1].get("model_size_mb", 0) or 0)
        most_params   = max(ordered, key=lambda x: x[1].get("total_params",  0) or 0)

        ew_name = edge_winner[1].get("model_name", edge_winner[0])
        sw_name = server_winner[1].get("model_name", server_winner[0])
        mw_name = mobile_winner[1].get("model_name", mobile_winner[0])
        sm_name = smallest[1].get("model_name", smallest[0])
        mp_name = most_params[1].get("model_name", most_params[0])

        _h("| Criterion | Recommended Model | Rationale |")
        _h("|-----------|------------------|-----------|")
        _h(f"| Edge / embedded | **{ew_name}** | Highest edge deployment score |")
        _h(f"| Mobile app | **{mw_name}** | Best mobile suitability score |")
        _h(f"| Server inference | **{sw_name}** | Highest server score (more capacity) |")
        _h(f"| Smallest footprint | **{sm_name}** | Least disk space required |")
        _h(f"| Most capable (proxy) | **{mp_name}** | Largest parameter count |")
        _h("")
        _h("**Per-model summary:**")
        _h("")
        for sid, card in ordered:
            name  = card.get("model_name", sid)
            arch  = _detect_arch(card)
            e_sc  = _edge_score(card)
            s_sc  = _server_score(card)
            tips  = _optimization_tips(card)
            _h(f"- **{name}** — {arch}. "
               f"Edge: {e_sc}/100 · Server: {s_sc}/100. "
               f"Top optimization: _{tips[0].split(':')[0].replace('**', '')}_")
    _h("")
    _h("---")
    _h("*Report generated offline by Model Inspector — no data left this machine.*")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _md_table(rows: List[Tuple]) -> str:
    """Convert a list of rows (first row = header) to a markdown table string."""
    if not rows:
        return ""
    widths = [max(len(str(r[c])) for r in rows) for c in range(len(rows[0]))]
    lines  = []
    for i, row in enumerate(rows):
        line = "| " + " | ".join(str(row[c]).ljust(widths[c]) for c in range(len(row))) + " |"
        lines.append(line)
        if i == 0:  # separator after header
            lines.append("| " + " | ".join("-" * widths[c] for c in range(len(row))) + " |")
    return "\n".join(lines)


def _fmt_flops(f: Optional[float]) -> str:
    if f is None:
        return "—"
    if f >= 1e12:
        return f"{f/1e12:.2f} TFLOPs"
    if f >= 1e9:
        return f"{f/1e9:.2f} GFLOPs"
    if f >= 1e6:
        return f"{f/1e6:.1f} MFLOPs"
    return f"{f:.0f} FLOPs"
