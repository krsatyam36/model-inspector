'use strict';
/* ═══════════════════════════════════════════════════════════
   Path Tracer — draws glowing weight-connection paths on the
   NeuronViewCanvas after attribution + /api/weight_path.
═══════════════════════════════════════════════════════════ */

window._weightConnections = [];
window._pathsNeedRefetch  = false;

// ── Fetch connections from backend and trigger redraw ──────────────
async function fetchAndDrawPaths() {
  try {
    const res = await fetch('/api/weight_path');
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    window._weightConnections = data.connections || [];
    window._pathsNeedRefetch  = false;

    if (window.neuronVC) {
      window.neuronVC._dirty = true;
      window.neuronVC._offBase = null;
      window.neuronVC._sched(true);
    }

    const n = window._weightConnections.length;
    if (n > 0) showToast(`⚡ ${n} decision paths lit up`);
  } catch (e) {
    console.warn('Path tracer:', e);
  }
}

// ── Render path traces to an OffscreenCanvas ───────────────────────
function renderPathTraces(layout, connections, canvasW, canvasH) {
  if (!connections.length || !layout.length) return null;

  const off = new OffscreenCanvas(canvasW, canvasH);
  const ctx = off.getContext('2d');

  // Build lookup: layerId → column
  const colByLayerId = {};
  layout.forEach(col => { colByLayerId[col.layer.id] = col; });

  // Normalise scores
  const maxScore = Math.max(...connections.map(c => c.score), 1e-9);

  // Sort so brightest lines are drawn last (on top)
  const sorted = [...connections].sort((a, b) => a.score - b.score);

  sorted.forEach(conn => {
    const srcCol = colByLayerId[conn.src_layer];
    const dstCol = colByLayerId[conn.dst_layer];
    if (!srcCol || !dstCol) return;

    const srcN = srcCol.neurons[conn.src_ch % srcCol.neurons.length];
    const dstN = dstCol.neurons[conn.dst_ch % dstCol.neurons.length];
    if (!srcN || !dstN) return;

    const norm  = Math.min(conn.score / maxScore, 1);
    const alpha = 0.10 + norm * 0.80;
    const lw    = 0.5  + norm * 2.5;
    // Distinct hue per source channel: hue 0–300° mapped to src_ch
    const totalSrcCh = srcCol.neurons.length || 1;
    const hue = Math.round((conn.src_ch / totalSrcCh) * 300);
    const col   = norm > 0.5
      ? `hsl(${hue},90%,${65 + norm*20}%)`   // bright for hot paths
      : `hsl(${hue},60%,45%)`;

    const midX = (srcN.x + dstN.x) / 2;

    ctx.beginPath();
    ctx.moveTo(srcN.x + 5, srcN.y);
    ctx.bezierCurveTo(midX, srcN.y, midX, dstN.y, dstN.x - 5, dstN.y);
    ctx.strokeStyle = col;
    ctx.lineWidth   = lw;
    ctx.globalAlpha = alpha;

    // Glow for the hottest 25% connections — shadowColor uses the same channel hue
    if (norm > 0.75) {
      ctx.save();
      ctx.shadowBlur  = 4 + norm * 16;
      ctx.shadowColor = `hsl(${hue},100%,75%)`;
      ctx.stroke();
      ctx.restore();
    } else {
      ctx.stroke();
    }
  });

  ctx.globalAlpha = 1;
  return off;
}

// ── Monkey-patch NeuronViewCanvas to composite path traces ─────────
// We wait until NeuronViewCanvas is defined (it lives in app.js).
function _patchNeuronCanvas() {
  if (typeof NeuronViewCanvas === 'undefined') {
    setTimeout(_patchNeuronCanvas, 200);
    return;
  }

  const _origPaint = NeuronViewCanvas.prototype._paint;
  NeuronViewCanvas.prototype._paint = function () {
    _origPaint.call(this);

    if (!window._weightConnections?.length || !this._layout?.length) return;

    const traceCanvas = renderPathTraces(
      this._layout,
      window._weightConnections,
      this.canvas.width,
      this.canvas.height,
    );
    if (traceCanvas) this.ctx.drawImage(traceCanvas, 0, 0);
  };
}

document.addEventListener('DOMContentLoaded', _patchNeuronCanvas);
