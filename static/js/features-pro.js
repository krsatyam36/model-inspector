'use strict';
/* ═══════════════════════════════════════════════════════════
   Pro Features — advanced analysis tools for ML engineers
═══════════════════════════════════════════════════════════ */

window._weightStatsCache = null;
window._flopsCache        = null;
window._sensitivityCache  = null;
window._bnStatsCache      = null;
window._gradcamBlob       = null;   // last image blob used for gradcam

// ── Weight stats ───────────────────────────────────────────────────
async function fetchWeightStats() {
  if (window._weightStatsCache) return window._weightStatsCache;
  try {
    const res = await fetch('/api/weight_stats');
    if (!res.ok) throw new Error(await res.text());
    window._weightStatsCache = await res.json();
    return window._weightStatsCache;
  } catch (e) {
    console.warn('weight_stats:', e);
    return null;
  }
}

function drawWeightHistogram(layerId, canvasEl) {
  const ws = window._weightStatsCache;
  const data = ws?.[layerId];
  if (!data?.histogram) {
    const ctx = canvasEl.getContext('2d');
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--text-muted').trim();
    ctx.font = '10px Inter, sans-serif';
    ctx.fillText('No weight data', 4, 14);
    return;
  }
  const { bins, counts } = data.histogram;
  const ctx  = canvasEl.getContext('2d');
  const W    = canvasEl.width  = canvasEl.offsetWidth  || 220;
  const H    = canvasEl.height = canvasEl.offsetHeight || 60;
  ctx.clearRect(0, 0, W, H);

  const maxC = Math.max(...counts, 1);
  const bw   = W / counts.length;

  counts.forEach((c, i) => {
    const binMid = (bins[i] + bins[i + 1]) / 2;
    const barH   = (c / maxC) * (H - 4);
    ctx.fillStyle = binMid < 0 ? '#fc8181' : binMid > 0 ? '#4f8ef7' : '#718096';
    ctx.fillRect(i * bw, H - barH, bw - 1, barH);
  });

  // Zero line
  const zeroX = bins.findIndex(b => b >= 0) * bw;
  ctx.strokeStyle = '#ffffff44';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, 0); ctx.lineTo(zeroX, H); ctx.stroke();
}

// ── Dead neuron detector ───────────────────────────────────────────
function getDeadNeurons(layerId) {
  const scores = attribution?.[layerId]?.channel_scores || [];
  if (!scores.length) return null;
  const dead  = scores.filter(s => s < 1e-5).length;
  return { count: dead, total: scores.length, pct: Math.round(dead / scores.length * 100) };
}

// ── Activation sparsity ────────────────────────────────────────────
function getActivationSparsity(layerId) {
  const fm = featureMaps?.[layerId];
  if (!fm) return null;
  const scores = attribution?.[layerId]?.channel_scores || [];
  if (!scores.length) {
    // Approximate from stats
    const sparsePct = fm.stats.mean < 0.01 ? 90 : fm.stats.mean < 0.05 ? 50 : 20;
    return { pct: sparsePct, label: sparsePct > 70 ? 'High' : sparsePct > 40 ? 'Medium' : 'Low' };
  }
  const sparse = scores.filter(s => s < 0.01).length;
  const pct    = Math.round(sparse / scores.length * 100);
  return { pct, label: pct > 70 ? 'High' : pct > 40 ? 'Medium' : 'Low' };
}

// ── Skip connection detection ──────────────────────────────────────
function detectSkipConnections() {
  if (!modelData) return [];
  const inDegree = {};
  modelData.edges.forEach(e => {
    inDegree[e.target] = (inDegree[e.target] || 0) + 1;
  });
  return Object.entries(inDegree)
    .filter(([, d]) => d > 1)
    .map(([id]) => id);
}

function highlightSkipConnections() {
  if (!cy || !modelData) return;
  const ids = detectSkipConnections();
  ids.forEach(id => {
    cy.$('#' + id).addClass('skip-conn');
    const item = document.querySelector(`.layer-item[data-id="${id}"]`);
    if (item && !item.querySelector('.skip-conn-badge')) {
      const b = document.createElement('span');
      b.className = 'skip-conn-badge';
      b.title = 'Skip / residual connection';
      b.textContent = '↩';
      item.appendChild(b);
    }
  });
  if (ids.length) showToast(`↩ ${ids.length} skip connections highlighted`);
}

// ── Export architecture PNG ────────────────────────────────────────
function exportArchPNG() {
  if (!cy) return;
  const dataUrl = cy.png({ full: true, scale: 2, bg: getComputedStyle(document.body).getPropertyValue('--bg-0').trim() || '#0c0f18' });
  const a = document.createElement('a');
  a.href = dataUrl;
  a.download = (modelData?.model_name || 'model') + '_architecture.png';
  a.click();
  showToast('Architecture PNG exported ✓');
}

// ── Copy layer JSON ────────────────────────────────────────────────
function copyLayerJSON(nodeData) {
  const text = JSON.stringify(nodeData, null, 2);
  navigator.clipboard.writeText(text)
    .then(() => showToast('Layer JSON copied ✓'))
    .catch(() => showToast('Copy failed — check browser permissions'));
}

// ── Pruning candidates ─────────────────────────────────────────────
function getPruningCandidates() {
  if (!modelData) return [];
  return modelData.nodes
    .map(n => {
      const sp   = getActivationSparsity(n.id);
      const dead = getDeadNeurons(n.id);
      const score = (sp?.pct || 0) + (dead ? dead.pct * 0.5 : 0);
      return { id: n.id, name: n.name, type: n.layer_type, score, sp, dead };
    })
    .filter(x => x.score > 30)
    .sort((a, b) => b.score - a.score)
    .slice(0, 8)
    .map(x => ({
      id: x.id, name: x.name,
      reason: `Sparsity ${x.sp?.pct ?? '?'}%${x.dead ? `, ${x.dead.pct}% dead neurons` : ''}`,
    }));
}

function showPruningModal() {
  const candidates = getPruningCandidates();
  const existing = document.getElementById('pruning-modal');
  if (existing) existing.remove();

  const modal = document.createElement('div');
  modal.id = 'pruning-modal';
  modal.className = 'report-modal-overlay';
  modal.innerHTML = `
    <div class="report-modal-inner" style="max-width:480px">
      <div class="report-modal-header">
        <span>✂️ Pruning Candidates</span>
        <button onclick="this.closest('#pruning-modal').remove()">✕</button>
      </div>
      <div style="padding:16px;font-size:12px;color:var(--text-secondary);line-height:1.6">
        ${candidates.length
          ? `<p style="margin-bottom:10px;color:var(--text-muted)">Layers with high sparsity or many dead neurons are safe pruning targets:</p>
             ${candidates.map(c => `<div style="padding:6px 0;border-bottom:1px solid var(--border)">
               <span style="color:var(--text-primary);font-weight:600">${c.name}</span><br>
               <span style="color:var(--text-muted)">${c.reason}</span>
             </div>`).join('')}`
          : '<p>No obvious pruning candidates found — the model looks healthy!</p>'
        }
      </div>
    </div>`;
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  document.body.appendChild(modal);
}

// ── Anomaly detection ──────────────────────────────────────────────
function detectAnomalies() {
  if (!featureMaps) return { anomalyIds: [], reasons: {} };
  const entries = Object.entries(featureMaps)
    .map(([id, fm]) => ({ id, mean: Math.abs(fm.stats?.mean || 0) }))
    .filter(x => x.mean > 0);

  if (entries.length < 3) return { anomalyIds: [], reasons: {} };

  const vals = entries.map(x => x.mean);
  const avg  = vals.reduce((a, b) => a + b, 0) / vals.length;
  const std  = Math.sqrt(vals.map(v => (v - avg) ** 2).reduce((a, b) => a + b, 0) / vals.length);

  const anomalyIds = [];
  const reasons    = {};
  entries.forEach(({ id, mean }) => {
    if (Math.abs(mean - avg) > 2.5 * std) {
      anomalyIds.push(id);
      reasons[id] = mean > avg ? 'Unusually high activation (possible exploding)' : 'Unusually low activation (possible vanishing)';
    }
  });
  return { anomalyIds, reasons };
}

function showAnomalyBadges() {
  const { anomalyIds, reasons } = detectAnomalies();
  anomalyIds.forEach(id => {
    cy?.$('#' + id).addClass('anomaly');
    const item = document.querySelector(`.layer-item[data-id="${id}"]`);
    if (item && !item.querySelector('.anomaly-badge')) {
      const b = document.createElement('span');
      b.className = 'anomaly-badge';
      b.title = reasons[id] || 'Anomalous activation';
      b.textContent = '⚠';
      item.appendChild(b);
    }
  });
  if (anomalyIds.length) showToast(`⚠ ${anomalyIds.length} anomalous layers flagged`);
}

// ── Grad-flow health ───────────────────────────────────────────────
function getGradFlowHealth() {
  if (!attribution) return { status: 'unknown', detail: 'Run attribution first' };
  const importances = Object.values(attribution).map(a => a.importance || 0);
  if (importances.length < 4) return { status: 'unknown', detail: 'Not enough layers' };

  const half  = Math.floor(importances.length / 2);
  const first = importances.slice(0, half).reduce((a, b) => a + b, 0) / half;
  const last  = importances.slice(half).reduce((a, b) => a + b, 0) / (importances.length - half);

  if (last < first * 0.01) return { status: 'vanishing', detail: 'Later layers have near-zero gradient — possible vanishing gradient' };
  if (last > first * 100)  return { status: 'exploding', detail: 'Gradients grow massively toward the output — possible exploding gradient' };
  return { status: 'healthy', detail: 'Gradients flow evenly through the network ✓' };
}

// ── Dtype info ─────────────────────────────────────────────────────
async function fetchDtypeInfo() {
  if (window._dtypeInfoCache) return window._dtypeInfoCache;
  try {
    const res = await fetch('/api/dtype_info');
    if (!res.ok) return null;
    window._dtypeInfoCache = await res.json();
    return window._dtypeInfoCache;
  } catch (e) {
    console.warn('dtype_info:', e);
    return null;
  }
}

// ── Model report card ──────────────────────────────────────────────
async function generateReport() {
  if (!modelData) { showToast('Load a model first'); return; }

  const health  = getGradFlowHealth();
  const prune   = getPruningCandidates();
  const { anomalyIds } = detectAnomalies();
  const flops   = window._flopsCache;
  const dtype   = await fetchDtypeInfo();

  let md = `# Model Report Card\n\n`;
  md += `**Model:** ${modelData.model_name}  \n`;
  md += `**Framework:** ${modelData.framework}  \n`;
  md += `**Total Parameters:** ${modelData.total_params.toLocaleString()}  \n`;
  md += `**Trainable Parameters:** ${modelData.trainable_params.toLocaleString()}  \n`;
  md += `**File Size:** ${modelData.model_size_mb} MB  \n\n`;

  md += `## Architecture\n`;
  md += `- **Layers:** ${modelData.nodes.length}\n`;
  const cats = {};
  modelData.nodes.forEach(n => { cats[n.category] = (cats[n.category] || 0) + 1; });
  Object.entries(cats).forEach(([c, n]) => { md += `- ${c}: ${n}\n`; });

  if (flops) {
    md += `\n## Compute\n`;
    md += `- **Total FLOPs:** ${(flops.total_flops / 1e9).toFixed(2)}G\n`;
    md += `- **Total Memory:** ${flops.total_memory_mb?.toFixed(1)} MB\n`;
  }

  // Precision / dtype section
  md += `\n## Precision & Data Types\n`;
  const dominantDtype = dtype?.dominant_dtype || modelData.weight_dtype || '—';
  md += `- **Weight Dtype:** ${dominantDtype}\n`;
  md += `- **Training Precision:** ${dtype?.training_precision || '—'}\n`;
  md += `- **Quantized:** ${dtype?.is_quantized ? 'Yes' : 'No'}\n`;
  md += `- **Mixed Precision:** ${dtype?.has_mixed_precision ? 'Yes' : 'No'}\n`;
  if (dtype?.effective_size_mb) {
    md += `- **Effective Param Memory:** ${dtype.effective_size_mb} MB\n`;
  }
  if (dtype?.dtype_pct && Object.keys(dtype.dtype_pct).length) {
    md += `- **Dtype Breakdown:**\n`;
    Object.entries(dtype.dtype_pct).forEach(([d, pct]) => {
      md += `  - ${d}: ${pct}%\n`;
    });
  }
  if (dtype?.quantization_note) {
    md += `- **Note:** ${dtype.quantization_note}\n`;
  }

  md += `\n## Health\n`;
  md += `- **Gradient Flow:** ${health.status} — ${health.detail}\n`;
  md += `- **Anomalous Layers:** ${anomalyIds.length}\n`;
  md += `- **Pruning Candidates:** ${prune.length}\n`;
  if (prune.length) prune.forEach(p => { md += `  - ${p.name}: ${p.reason}\n`; });

  md += `\n---\n*Generated by Model Inspector*\n`;

  _showReportModal(md);
}

function _showReportModal(markdown) {
  const existing = document.getElementById('report-modal');
  if (existing) existing.remove();

  const modal = document.createElement('div');
  modal.id = 'report-modal';
  modal.className = 'report-modal-overlay';
  modal.innerHTML = `
    <div class="report-modal-inner" id="report-modal-inner">
      <div class="report-modal-header">
        <span>📋 Model Report Card</span>
        <div style="display:flex;gap:8px">
          <button onclick="_downloadReport()" title="Download .md">⬇ Download</button>
          <button onclick="navigator.clipboard.writeText(document.getElementById('report-content').textContent);showToast('Copied ✓')" title="Copy">⎘ Copy</button>
          <button onclick="this.closest('#report-modal').remove()">✕</button>
        </div>
      </div>
      <pre id="report-content">${_escapeHtml(markdown)}</pre>
    </div>`;
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  document.body.appendChild(modal);
  window._lastReportMd = markdown;
}

function _downloadReport() {
  const blob = new Blob([window._lastReportMd || ''], { type: 'text/markdown' });
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = (modelData?.model_name || 'model') + '_report.md';
  a.click();
}

function _escapeHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── FLOPs ──────────────────────────────────────────────────────────
async function fetchFlops() {
  if (window._flopsCache) return window._flopsCache;
  try {
    const res = await fetch('/api/flops');
    if (!res.ok) throw new Error(await res.text());
    window._flopsCache = await res.json();
    return window._flopsCache;
  } catch (e) {
    console.warn('flops:', e);
    return null;
  }
}

function getLayerFlops(layerId) {
  return window._flopsCache?.layers?.[layerId] || null;
}

// ── GradCAM ────────────────────────────────────────────────────────
async function runGradCAM(imageBlob) {
  window._gradcamBlob = imageBlob;
  showToast('⏳ Computing GradCAM…');
  const fd = new FormData();
  fd.append('file', imageBlob, 'image.png');

  const [gcRes] = await Promise.allSettled([
    fetch('/api/gradcam', { method: 'POST', body: fd }),
  ]);

  const panel = _getOrCreateAnalysisPanel();
  panel.innerHTML = '';

  if (gcRes.status === 'fulfilled' && gcRes.value.ok) {
    const gc = await gcRes.value.json();
    panel.innerHTML += _analysisCard(
      '🔥 GradCAM',
      `Where the model focused`,
      gc.overlay_b64,
      gc.caption || `Target layer: ${gc.target_layer || 'last conv'}`,
    );
    panel.innerHTML += _analysisCard(
      '🌡️ Heat Map',
      `Raw activation heat`,
      gc.heatmap_b64,
      'Red = high attention, Blue = low attention',
    );
  }

  // Saliency — re-send file
  const fd2 = new FormData();
  fd2.append('file', imageBlob, 'image.png');
  try {
    const salR = await fetch('/api/saliency', { method: 'POST', body: fd2 });
    if (salR.ok) {
      const sal = await salR.json();
      panel.innerHTML += _analysisCard('🔍 Saliency',     'Which pixels matter most',  sal.saliency_b64, 'Vanilla gradient — brighter = more important');
      panel.innerHTML += _analysisCard('✨ SmoothGrad', 'Averaged saliency (cleaner)', sal.smooth_b64,   '20-run average with noise — more stable');
    }
  } catch {}

  showToast('GradCAM ready ✓');
}

function _getOrCreateAnalysisPanel() {
  let p = document.getElementById('analysis-panel');
  if (!p) {
    p = document.createElement('div');
    p.id = 'analysis-panel';
    p.className = 'analysis-grid';
    const bottomContent = document.getElementById('bottom-content');
    if (bottomContent) bottomContent.appendChild(p);
  }
  return p;
}

function _analysisCard(title, subtitle, b64, caption) {
  return `<div class="analysis-card">
    <div class="analysis-card-title">${title}</div>
    <div class="analysis-card-sub">${subtitle}</div>
    <img src="data:image/png;base64,${b64}" onclick="openLightbox(this.src)" title="Click to enlarge" style="cursor:pointer;width:100%;border-radius:4px;margin:4px 0">
    <div class="analysis-card-caption">${caption}</div>
  </div>`;
}

// ── Benchmark ──────────────────────────────────────────────────────
async function runBenchmark() {
  showToast('⏳ Benchmarking (20 runs)…');
  try {
    let body = undefined;
    if (window._lastImageBlob) {
      const fd = new FormData();
      fd.append('file', window._lastImageBlob, 'image.png');
      body = fd;
    }
    const res = await fetch('/api/benchmark?n_runs=20', { method: 'POST', body });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    showBenchmarkResult(data);
  } catch (e) {
    showToast('Benchmark failed: ' + e.message);
  }
}

function showBenchmarkResult(data) {
  const existing = document.getElementById('benchmark-modal');
  if (existing) existing.remove();

  const modal = document.createElement('div');
  modal.id = 'benchmark-modal';
  modal.className = 'report-modal-overlay';
  modal.innerHTML = `
    <div class="report-modal-inner" style="max-width:380px">
      <div class="report-modal-header">
        <span>⚡ Benchmark Results</span>
        <button onclick="document.getElementById('benchmark-modal').remove()">✕</button>
      </div>
      <div style="padding:16px;display:grid;grid-template-columns:1fr 1fr;gap:10px">
        ${_benchStat('Mean',  data.mean_ms.toFixed(1) + ' ms')}
        ${_benchStat('Min',   data.min_ms.toFixed(1)  + ' ms')}
        ${_benchStat('Max',   data.max_ms.toFixed(1)  + ' ms')}
        ${_benchStat('Std',   data.std_ms?.toFixed(1) + ' ms')}
        ${_benchStat('FPS',   data.fps?.toFixed(1))}
        ${_benchStat('📸/sec', data.fps?.toFixed(1) + ' images')}
      </div>
    </div>`;
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  document.body.appendChild(modal);
}

function _benchStat(label, value) {
  return `<div style="background:var(--bg-2);border:1px solid var(--border);border-radius:var(--r);padding:10px;text-align:center">
    <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:.5px">${label}</div>
    <div style="font-size:16px;font-weight:700;color:var(--accent);margin-top:2px">${value}</div>
  </div>`;
}
