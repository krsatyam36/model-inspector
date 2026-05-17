/**
 * compare.js — Multi-model comparison + AI deep-dive panel
 *
 * Exposes:
 *   initCompare()   — call once after DOM is ready
 *   openCompare()   — open the overlay
 *   closeCompare()  — close the overlay
 */

/* ─────────────────────────────────────────────────────────────────────────
   State
   ───────────────────────────────────────────────────────────────────────── */
let _compareOpen  = false;
let _aiStreaming  = false;
let _aiFullText   = '';
let _slotCount    = 0;          // tracks how many slots the user has added

/* ─────────────────────────────────────────────────────────────────────────
   Init
   ───────────────────────────────────────────────────────────────────────── */
function initCompare() {
  // Header compare button
  document.getElementById('btn-compare')?.addEventListener('click', openCompare);

  // Overlay close
  document.getElementById('compare-close-btn')?.addEventListener('click', closeCompare);
  document.getElementById('compare-overlay')?.addEventListener('click', e => {
    if (e.target.id === 'compare-overlay') closeCompare();
  });

  // Add current (primary) model
  document.getElementById('compare-add-primary-btn')?.addEventListener('click', _addPrimary);

  // File upload button
  const fileInput = document.getElementById('compare-file-input');
  fileInput?.addEventListener('change', e => {
    const files = Array.from(e.target.files || []);
    files.forEach(f => _uploadSlot(f));
    fileInput.value = '';
  });

  // AI button
  document.getElementById('compare-ai-btn')?.addEventListener('click', _runAI);

  // Keyboard: Escape closes
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && _compareOpen) closeCompare();
  });
}

/* ─────────────────────────────────────────────────────────────────────────
   Open / close
   ───────────────────────────────────────────────────────────────────────── */
function openCompare() {
  _compareOpen = true;
  const overlay = document.getElementById('compare-overlay');
  overlay.classList.remove('cmp-hidden');
  overlay.classList.add('cmp-visible');
  _refreshView();
}

function closeCompare() {
  _compareOpen = false;
  const overlay = document.getElementById('compare-overlay');
  overlay.classList.add('cmp-hidden');
  overlay.classList.remove('cmp-visible');
}

/* ─────────────────────────────────────────────────────────────────────────
   Slot management
   ───────────────────────────────────────────────────────────────────────── */
async function _addPrimary() {
  _setStatus('Adding current model…');
  try {
    const res = await fetch('/api/compare/slots/primary', { method: 'POST' });
    if (!res.ok) {
      const err = await res.json();
      _showCmpToast(err.detail || 'Failed to add primary model', 'error');
      return;
    }
    _slotCount++;
    _showCmpToast('Primary model added to comparison', 'ok');
    _refreshView();
  } catch (e) {
    _showCmpToast(`Error: ${e.message}`, 'error');
  } finally {
    _setStatus('');
  }
}

async function _uploadSlot(file) {
  _setStatus(`Loading ${file.name}…`);
  try {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/compare/slots/upload', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json();
      _showCmpToast(err.detail || `Failed to load ${file.name}`, 'error');
      return;
    }
    _slotCount++;
    _showCmpToast(`${file.name} added to comparison`, 'ok');
    _refreshView();
  } catch (e) {
    _showCmpToast(`Upload error: ${e.message}`, 'error');
  } finally {
    _setStatus('');
  }
}

async function _removeSlot(slotId) {
  try {
    await fetch(`/api/compare/slots/${slotId}`, { method: 'DELETE' });
    _refreshView();
  } catch (e) {
    _showCmpToast(`Remove failed: ${e.message}`, 'error');
  }
}

/* ─────────────────────────────────────────────────────────────────────────
   View rendering
   ───────────────────────────────────────────────────────────────────────── */
async function _refreshView() {
  // Fetch slot count first
  const slotsRes = await fetch('/api/compare/slots');
  const slotsData = await slotsRes.json();
  const count = slotsData.count || 0;

  // Update count badge
  const badge = document.getElementById('compare-count-badge');
  if (badge) badge.textContent = count === 0 ? 'No models' : `${count} model${count > 1 ? 's' : ''}`;

  // AI button state
  const aiBtn = document.getElementById('compare-ai-btn');
  if (aiBtn) aiBtn.disabled = count < 1 || _aiStreaming;

  if (count === 0) {
    _showEmpty();
    return;
  }

  // Fetch full diff data
  try {
    const diffRes = await fetch('/api/compare/diff');
    if (!diffRes.ok) { _showEmpty(); return; }
    const diff = await diffRes.json();
    _hideEmpty();
    _renderCards(diff);
    _renderTable(diff);
  } catch (e) {
    _showCmpToast(`Refresh failed: ${e.message}`, 'error');
  }
}

function _showEmpty() {
  document.getElementById('compare-empty')?.classList.remove('cmp-hidden');
  document.getElementById('compare-cards')?.classList.add('cmp-hidden');
  document.getElementById('compare-metrics')?.classList.add('cmp-hidden');
  document.getElementById('compare-ai-section')?.classList.add('cmp-hidden');
}

function _hideEmpty() {
  document.getElementById('compare-empty')?.classList.add('cmp-hidden');
  document.getElementById('compare-cards')?.classList.remove('cmp-hidden');
  document.getElementById('compare-metrics')?.classList.remove('cmp-hidden');
}

/* ─────────────────────────────────────────────────────────────────────────
   Model cards
   ───────────────────────────────────────────────────────────────────────── */
const _CAT_COLORS = {
  conv:       '#4f8ef7',
  linear:     '#38b2ac',
  norm:       '#48bb78',
  activation: '#ed8936',
  pool:       '#9f7aea',
  merge:      '#fc8181',
  dropout:    '#718096',
  upsample:   '#f6ad55',
  other:      '#a0aec0',
};

function _layerDistBar(catCounts, totalLayers) {
  if (!totalLayers) return '';
  const cats = ['conv','linear','norm','activation','pool','merge','dropout','upsample','other'];
  return cats.map(cat => {
    const n = catCounts[cat] || 0;
    if (!n) return '';
    const pct = (n / totalLayers * 100).toFixed(1);
    return `<div class="cmp-dist-seg" style="width:${pct}%;background:${_CAT_COLORS[cat]}"
                 title="${cat}: ${n} (${pct}%)"></div>`;
  }).join('');
}

function _renderCards(diff) {
  const container = document.getElementById('compare-cards');
  if (!container) return;

  const { slot_ids, slots } = diff;
  container.innerHTML = slot_ids.map(sid => {
    const c  = slots[sid];
    const di = c.dtype_info || {};
    const cc = c.category_counts || {};

    const badge = _frameworkBadgeColor(c.framework);
    const bar   = _layerDistBar(cc, c.total_layers);
    const quantTag = di.is_quantized
      ? '<span class="cmp-tag cmp-tag-quant">INT quantized</span>'
      : '';
    const mixedTag = di.has_mixed_precision
      ? '<span class="cmp-tag cmp-tag-mixed">mixed precision</span>'
      : '';

    return `
<div class="cmp-model-card" data-slot="${sid}">
  <div class="cmp-card-hdr">
    <div class="cmp-card-hdr-left">
      <span class="cmp-model-name" title="${c.model_name}">${_truncate(c.model_name, 22)}</span>
      <span class="cmp-fw-badge" style="background:${badge}">${c.framework}</span>
    </div>
    <button class="cmp-remove-btn" title="Remove from comparison"
            onclick="_removeSlot('${sid}')">✕</button>
  </div>

  <div class="cmp-card-tags">${quantTag}${mixedTag}</div>

  <div class="cmp-card-stats">
    <div class="cmp-stat"><span class="cmp-stat-lbl">Params</span><span class="cmp-stat-val">${_fmtNum(c.total_params)}</span></div>
    <div class="cmp-stat"><span class="cmp-stat-lbl">Size</span><span class="cmp-stat-val">${c.model_size_mb.toFixed(1)} MB</span></div>
    <div class="cmp-stat"><span class="cmp-stat-lbl">Layers</span><span class="cmp-stat-val">${c.total_layers}</span></div>
    <div class="cmp-stat"><span class="cmp-stat-lbl">Dtype</span><span class="cmp-stat-val">${c.weight_dtype}</span></div>
    <div class="cmp-stat"><span class="cmp-stat-lbl">Conv</span><span class="cmp-stat-val">${c.conv_layers}</span></div>
    <div class="cmp-stat"><span class="cmp-stat-lbl">Linear</span><span class="cmp-stat-val">${c.linear_layers}</span></div>
  </div>

  <div class="cmp-layer-dist" title="Layer type distribution">
    ${bar || '<span class="cmp-dist-empty">—</span>'}
  </div>
  <div class="cmp-dist-legend">
    ${Object.entries(_CAT_COLORS).filter(([k]) => cc[k]).map(([k,col]) =>
      `<span class="cmp-dist-label"><i style="background:${col}"></i>${k} ${cc[k]||0}</span>`
    ).join('')}
  </div>

  <div class="cmp-card-shapes">
    <div class="cmp-shape-row"><span class="cmp-shape-lbl">In</span><span class="cmp-shape-val">${_fmtShape(c.input_shape)}</span></div>
    <div class="cmp-shape-row"><span class="cmp-shape-lbl">Out</span><span class="cmp-shape-val">${_fmtShape(c.output_shape)}</span></div>
  </div>
</div>`;
  }).join('');
}

/* ─────────────────────────────────────────────────────────────────────────
   Metrics table
   ───────────────────────────────────────────────────────────────────────── */
function _renderTable(diff) {
  const wrap = document.getElementById('compare-table-wrap');
  if (!wrap) return;
  document.getElementById('compare-metrics')?.classList.remove('cmp-hidden');

  const { slot_ids, slots, metrics } = diff;

  // Header row
  const modelHeaders = slot_ids.map(sid =>
    `<th class="cmp-th-model">${_truncate(slots[sid].model_name, 16)}</th>`
  ).join('');

  // Data rows
  const rows = metrics.map(m => {
    const cells = slot_ids.map(sid => {
      const raw    = m.values[sid];
      const isWin  = m.winner === sid;
      const cls    = isWin ? 'cmp-cell cmp-cell-winner' : 'cmp-cell';
      const icon   = isWin ? ' 🏆' : '';
      return `<td class="${cls}">${_fmtVal(raw, m.fmt)}${icon}</td>`;
    }).join('');

    return `<tr class="cmp-row">
      <td class="cmp-row-name">${m.name}</td>
      ${cells}
    </tr>`;
  }).join('');

  wrap.innerHTML = `
<table class="cmp-table">
  <thead>
    <tr>
      <th class="cmp-th-metric">Metric</th>
      ${modelHeaders}
    </tr>
  </thead>
  <tbody>${rows}</tbody>
</table>`;
}

/* ─────────────────────────────────────────────────────────────────────────
   Deep analysis — fully offline, no API key required
   ───────────────────────────────────────────────────────────────────────── */
async function _runAI() {
  if (_aiStreaming) return;

  const section = document.getElementById('compare-ai-section');
  const output  = document.getElementById('compare-ai-output');
  const loading = document.getElementById('compare-ai-loading');
  const aiBtn   = document.getElementById('compare-ai-btn');

  section?.classList.remove('cmp-hidden');
  section?.scrollIntoView({ behavior: 'smooth', block: 'start' });

  _aiStreaming = true;
  if (aiBtn) { aiBtn.disabled = true; aiBtn.textContent = '⏳ Analysing…'; }
  if (output)  output.innerHTML = '';
  loading?.classList.remove('cmp-hidden');

  try {
    const res = await fetch('/api/compare/ai', { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      _showCmpToast(err.detail || 'Analysis failed', 'error');
      return;
    }
    const data = await res.json();
    if (output) output.innerHTML = _renderMarkdown(data.report || '_No report generated._');
  } catch (e) {
    _showCmpToast(`Analysis error: ${e.message}`, 'error');
  } finally {
    _aiStreaming = false;
    loading?.classList.add('cmp-hidden');
    if (aiBtn) { aiBtn.disabled = false; aiBtn.textContent = '🔍 Deep Analysis'; }
  }
}

/* ─────────────────────────────────────────────────────────────────────────
   Markdown renderer — uses marked.js if available, else basic fallback
   ───────────────────────────────────────────────────────────────────────── */
function _renderMarkdown(md) {
  if (typeof marked !== 'undefined') {
    marked.setOptions({ breaks: true, gfm: true });
    return marked.parse(md);
  }
  // Basic fallback: convert headers, bold, lists, tables to HTML
  return md
    .replace(/^## (.+)$/gm, '<h3 class="cmp-md-h3">$1</h3>')
    .replace(/^### (.+)$/gm, '<h4 class="cmp-md-h4">$1</h4>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.+?)`/g, '<code class="cmp-md-code">$1</code>')
    .replace(/^\- (.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/^(?!<[hul])/gm, '<p>')
    .replace(/(?<![>])$/gm, '</p>');
}

/* ─────────────────────────────────────────────────────────────────────────
   Helpers
   ───────────────────────────────────────────────────────────────────────── */
function _fmtNum(n) {
  if (n == null) return '—';
  if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
  return String(n);
}

function _fmtVal(v, fmt) {
  if (v == null || v === undefined) return '<span class="cmp-null">—</span>';
  switch (fmt) {
    case 'number':  return _fmtNum(v);
    case 'int':     return v.toLocaleString();
    case 'decimal': return typeof v === 'number' ? v.toFixed(2) : v;
    case 'pct':     return typeof v === 'number' ? (v * 100).toFixed(1) + '%' : v;
    case 'flops':   return _fmtNum(v);
    case 'bool':    return v ? '✓ Yes' : '✗ No';
    case 'text':
    default:        return `<span title="${v}">${_truncate(String(v), 20)}</span>`;
  }
}

function _fmtShape(shape) {
  if (!shape || !shape.length) return '—';
  return '[' + shape.join(' × ') + ']';
}

function _truncate(s, max) {
  return s && s.length > max ? s.slice(0, max - 1) + '…' : (s || '—');
}

function _frameworkBadgeColor(fw) {
  const f = (fw || '').toLowerCase();
  if (f.includes('pytorch') || f.includes('torch')) return '#ee4c2c';
  if (f.includes('onnx'))                            return '#005cbc';
  if (f.includes('tensorflow') || f.includes('tf')) return '#ff6f00';
  if (f.includes('tflite'))                          return '#ff8f00';
  if (f.includes('safetensors'))                     return '#7c3aed';
  if (f.includes('gguf'))                            return '#059669';
  if (f.includes('openvino'))                        return '#0068b5';
  if (f.includes('ncnn'))                            return '#e11d48';
  if (f.includes('coreml'))                          return '#1d4ed8';
  if (f.includes('paddle'))                          return '#3b82f6';
  if (f.includes('scikit') || f.includes('sklearn')) return '#f59e0b';
  return '#6b7280';
}

function _setStatus(msg) {
  const el = document.getElementById('compare-status');
  if (el) { el.textContent = msg; el.style.display = msg ? 'block' : 'none'; }
}

function _showCmpToast(msg, type = 'ok') {
  // Re-use main app toast if available, else console
  if (typeof showToast === 'function') { showToast(msg); return; }
  const el = document.getElementById('toast');
  if (el) {
    el.textContent = msg;
    el.className   = type === 'error' ? 'toast-error' : '';
    el.style.opacity = 1;
    setTimeout(() => { el.style.opacity = 0; }, 3000);
  }
}

/* Export */
window.initCompare  = initCompare;
window.openCompare  = openCompare;
window.closeCompare = closeCompare;
window._removeSlot  = _removeSlot;   // used inline in card HTML
