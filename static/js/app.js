/* ════════════════════════════════════════════════════════
   Model Inspector — App v2
   Architecture view  (Cytoscape, horizontal LR)
   Neuron view        (Canvas, individual neurons per layer)
   Activation overlay (nodes coloured by energy after inference)
   Decision path      (gradient attribution glow after "Light up")
════════════════════════════════════════════════════════ */

'use strict';

// ── Globals ────────────────────────────────────────────────────────
// Exposed on window so features-pro.js / features-kids.js can read them
let cy          = null;
let modelData   = null;
let featureMaps = null;   // inference result
let attribution = null;   // gradient attribution result
let selectedId  = null;
let viewMode    = 'arch'; // 'arch' | 'neuron'
let bottomOpen  = false;

let neuronVC    = null;   // NeuronViewCanvas instance

// Feature-map image cache: {layer_id: [b64_png, ...]}
// Stats/shapes live in featureMaps; actual PNGs are fetched lazily and cached here.
window._fmCache = {};

// Font-size — applied immediately before DOM loads
const _FONT_STEPS = [11, 12, 13, 14, 15, 16];
let _fontIdx = (() => {
  const s = localStorage.getItem('mi-font-size-idx');
  return s !== null ? Math.max(0, Math.min(_FONT_STEPS.length - 1, parseInt(s, 10))) : 2;
})();
document.documentElement.style.zoom = _FONT_STEPS[_fontIdx] / 13;

function adjustFontSize(delta) {
  _fontIdx = Math.max(0, Math.min(_FONT_STEPS.length - 1, _fontIdx + delta));
  document.documentElement.style.zoom = _FONT_STEPS[_fontIdx] / 13;
  localStorage.setItem('mi-font-size-idx', _fontIdx);
}

// Proxy globals onto window for cross-script access
Object.defineProperties(window, {
  modelData:   { get: () => modelData,   set: v => { modelData   = v; }, configurable: true },
  featureMaps: { get: () => featureMaps, set: v => { featureMaps = v; }, configurable: true },
  attribution: { get: () => attribution, set: v => { attribution = v; }, configurable: true },
  cy:          { get: () => cy,          set: v => { cy          = v; }, configurable: true },
  neuronVC:    { get: () => neuronVC,    set: v => { neuronVC    = v; }, configurable: true },
});

// ── Category palette ───────────────────────────────────────────────
const CAT = {
  conv:       { color: '#4f8ef7', label: 'Convolution'    },
  norm:       { color: '#48bb78', label: 'Normalization'   },
  activation: { color: '#ed8936', label: 'Activation'      },
  pool:       { color: '#9f7aea', label: 'Pooling'         },
  linear:     { color: '#38b2ac', label: 'Linear / Dense'  },
  dropout:    { color: '#718096', label: 'Dropout'         },
  upsample:   { color: '#f6ad55', label: 'Upsample'        },
  merge:      { color: '#fc8181', label: 'Merge / Skip'    },
  other:      { color: '#63758a', label: 'Other'           },
};
const catColor = c => (CAT[c] || CAT.other).color;

// ── Bootstrap ──────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  injectLoadingOverlay();
  injectTooltip();
  buildLegend();
  fetchModel();

  document.getElementById('btn-fit').onclick    = fitView;
  document.getElementById('btn-layout').onclick = () => { if (viewMode === 'arch') runLayout(); else neuronVC?.draw(); };
  document.getElementById('sidebar-search').addEventListener('input', filterSidebar);
});

// ── Loading ────────────────────────────────────────────────────────
function injectLoadingOverlay() {
  const el = document.createElement('div');
  el.id = 'loading-overlay';
  el.innerHTML = `<div class="spinner"></div><p id="loading-msg">Loading model…</p>`;
  document.body.appendChild(el);
}
function hideLoading() {
  const el = document.getElementById('loading-overlay');
  el.classList.add('fade-out');
  setTimeout(() => el.remove(), 450);
}
function setLoadingMsg(m) {
  const el = document.getElementById('loading-msg');
  if (el) el.textContent = m;
}

// ── Fetch model ────────────────────────────────────────────────────
async function fetchModel() {
  try {
    const res = await fetch('/api/model');
    if (res.status === 503) {
      // No model loaded yet — show the drop-to-start state
      setLoadingMsg('Drop a model file to begin');
      hideLoading();
      showNoModelState();
      return;
    }
    if (!res.ok) throw new Error(await res.text());
    modelData = await res.json();
    renderHeader(modelData);
    renderSidebar(modelData.nodes);
    initCytoscape(modelData);
    hideLoading();
    showToast('✓ ' + modelData.model_name + ' loaded');
  } catch (err) {
    setLoadingMsg('Error: ' + err.message);
  }
}

function showNoModelState() {
  const cy = document.getElementById('cy');
  if (cy) {
    cy.innerHTML = `
      <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                  height:100%;gap:16px;color:var(--text-muted)">
        <div style="font-size:48px">⊕</div>
        <div style="font-size:16px;font-weight:600;color:var(--text-primary)">No model loaded</div>
        <div style="font-size:13px;text-align:center;max-width:320px">
          Drag and drop a <code>.pt</code>, <code>.pth</code>, <code>.onnx</code>,
          <code>.h5</code> or <code>.keras</code> file onto the sidebar drop zone,
          or click it to browse.
        </div>
      </div>`;
  }
}

// ── Header ─────────────────────────────────────────────────────────
function renderHeader(d) {
  document.getElementById('model-name').textContent      = d.model_name;
  document.getElementById('framework-badge').textContent = d.framework;
  document.getElementById('stat-params').textContent     = fmt(d.total_params);
  document.getElementById('stat-trainable').textContent  = fmt(d.trainable_params);
  document.getElementById('stat-size').textContent       = d.model_size_mb + ' MB';
  document.getElementById('stat-layers').textContent     = d.nodes.length;
  document.title = 'Model Inspector — ' + d.model_name;

  // Dtype badge
  const dtypeEl = document.getElementById('stat-dtype');
  if (dtypeEl && d.weight_dtype) {
    dtypeEl.textContent = d.weight_dtype;
    dtypeEl.parentElement.title = 'Dominant weight precision';
    const colours = {
      float32: '#4f8ef7', float16: '#48bb78', bfloat16: '#48bb78',
      int8: '#ed8936', uint8: '#ed8936', float64: '#9f7aea',
    };
    dtypeEl.style.color = colours[d.weight_dtype] || 'var(--text-primary)';
  }

  // Show/hide inference panel based on whether the format supports it
  const dropZone = document.getElementById('drop-zone');
  const inferenceResults = document.getElementById('inference-results');
  const noInferenceMsg = document.getElementById('no-inference-msg');

  if (d.inference_capable === false) {
    if (dropZone) dropZone.style.display = 'none';
    if (inferenceResults) inferenceResults.style.display = 'none';
    if (!noInferenceMsg) {
      const msg = document.createElement('div');
      msg.id = 'no-inference-msg';
      msg.style.cssText = 'display:flex;align-items:center;justify-content:center;height:100%;gap:10px;color:var(--text-muted);font-size:12px;padding:16px;text-align:center;';
      msg.innerHTML = `<span style="font-size:20px">📦</span><span><strong style="color:var(--text-secondary)">${d.framework}</strong> is a weights-only format — inference is not supported. You can still inspect the graph, weight statistics, and layer details.</span>`;
      const bottomContent = document.getElementById('bottom-content');
      if (bottomContent) bottomContent.appendChild(msg);
    } else {
      noInferenceMsg.style.display = 'flex';
      noInferenceMsg.querySelector('span:last-child').innerHTML = `<strong style="color:var(--text-secondary)">${d.framework}</strong> is a weights-only format — inference is not supported. You can still inspect the graph, weight statistics, and layer details.`;
    }
  } else {
    if (dropZone) dropZone.style.display = '';
    if (noInferenceMsg) noInferenceMsg.style.display = 'none';
  }
}

function fmt(n) {
  if (n >= 1e9) return (n/1e9).toFixed(2)+'B';
  if (n >= 1e6) return (n/1e6).toFixed(2)+'M';
  if (n >= 1e3) return (n/1e3).toFixed(1)+'K';
  return String(n);
}

// ── Sidebar ─────────────────────────────────────────────────────────
function renderSidebar(nodes) {
  const list = document.getElementById('layer-list');
  list.innerHTML = '';
  const counts = {};
  nodes.forEach(n => { counts[n.category] = (counts[n.category]||0)+1; });
  document.getElementById('sidebar-stats').textContent =
    Object.entries(counts).map(([k,v]) => `${v} ${k}`).join('  ·  ');

  nodes.forEach(node => {
    const el = document.createElement('div');
    el.className = 'layer-item';
    el.dataset.id = node.id;
    const c = catColor(node.category);
    el.innerHTML = `
      <div class="layer-dot" style="background:${c}"></div>
      <span class="layer-item-name" title="${node.name}">${node.name}</span>
      <span class="layer-item-type">${node.layer_type}</span>`;
    el.onclick = () => selectNode(node.id, true);
    list.appendChild(el);
  });
}

function filterSidebar() {
  const q = document.getElementById('sidebar-search').value.toLowerCase();
  document.querySelectorAll('.layer-item').forEach(el => {
    const text = el.querySelector('.layer-item-name').title.toLowerCase()
               + el.querySelector('.layer-item-type').textContent.toLowerCase();
    el.style.display = (!q || text.includes(q)) ? '' : 'none';
  });
}

// ── View switching ─────────────────────────────────────────────────
function setView(mode) {
  viewMode = mode;
  document.getElementById('btn-arch-view').classList.toggle('active',   mode === 'arch');
  document.getElementById('btn-neuron-view').classList.toggle('active', mode === 'neuron');
  document.getElementById('arch-view').classList.toggle('active',   mode === 'arch');
  document.getElementById('neuron-view').classList.toggle('active',  mode === 'neuron');

  if (mode === 'neuron') {
    if (!neuronVC) neuronVC = new NeuronViewCanvas();
    else neuronVC.draw();
  }
}

function fitView() {
  if (viewMode === 'arch' && cy) cy.fit(undefined, 40);
  else if (viewMode === 'neuron' && neuronVC) neuronVC.scrollToStart();
}

// ── Cytoscape ──────────────────────────────────────────────────────
function initCytoscape(data) {
  cytoscape.use(cytoscapeDagre);

  const els = [];
  data.nodes.forEach(n => {
    const w = n.total_params > 0
      ? Math.max(70, Math.min(130, 70 + Math.log10(n.total_params + 1) * 9))
      : 70;
    els.push({ data: {
      id: n.id, label: n.layer_type, sub: shortName(n.name),
      color: catColor(n.category), w, nodeRef: n
    }});
  });
  data.edges.forEach((e, i) => {
    els.push({ data: { id:'e'+i, source: e.source, target: e.target }});
  });

  cy = cytoscape({
    container: document.getElementById('cy'),
    elements: els,
    style: cyStyle(),
    layout: { name: 'preset' },
    wheelSensitivity: 0.3,
    minZoom: 0.03,
    maxZoom: 5,
  });

  runLayout();
  cy.on('tap', 'node', e => selectNode(e.target.id(), false));
  cy.on('tap', e => { if (e.target === cy) deselect(); });
}

function cyStyle() {
  return [
    { selector: 'node', style: {
        shape: 'round-rectangle', width: 'data(w)', height: 32,
        'background-color': 'data(color)', 'background-opacity': 0.85,
        'border-width': 1.5, 'border-color': 'data(color)', 'border-opacity': 0.4,
        label: 'data(label)', 'text-valign': 'center', 'text-halign': 'center',
        'font-size': 10, 'font-weight': 600, color: '#fff',
        'text-wrap': 'none', 'z-index': 10,
        'transition-property': 'background-opacity,border-width,border-opacity,background-color',
        'transition-duration': '0.2s',
    }},
    { selector: 'node.selected', style: {
        'border-width': 3, 'border-color': '#fff', 'border-opacity': 1,
        'background-opacity': 1, 'z-index': 20,
    }},
    { selector: 'node.dimmed', style: {
        'background-opacity': 0.12, 'border-opacity': 0.08,
        color: 'rgba(255,255,255,0.15)',
    }},
    { selector: 'node.attr-hot', style: {
        'border-color': '#ffdd00', 'border-width': 3, 'border-opacity': 1,
        'background-opacity': 1, 'z-index': 25,
    }},
    { selector: 'edge', style: {
        width: 1.5, 'line-color': '#2c3752',
        'target-arrow-color': '#2c3752', 'target-arrow-shape': 'triangle',
        'curve-style': 'bezier', 'arrow-scale': 0.7, 'z-index': 1,
        'transition-property': 'line-color,target-arrow-color,opacity,width',
        'transition-duration': '0.2s',
    }},
    { selector: 'edge.highlighted', style: {
        'line-color': '#4f8ef7', 'target-arrow-color': '#4f8ef7', width: 2.5, 'z-index': 5,
    }},
    { selector: 'edge.attr-path', style: {
        'line-color': '#ffdd00', 'target-arrow-color': '#ffdd00', width: 2.5, 'z-index': 6,
        'line-style': 'solid',
    }},
    { selector: 'edge.dimmed', style: { opacity: 0.08 }},
  ];
}

function runLayout() {
  if (!cy) return;
  cy.layout({
    name: 'dagre', rankDir: 'LR',        // ← horizontal
    nodeSep: 20, rankSep: 60, padding: 50,
    animate: true, animationDuration: 350, animationEasing: 'ease-out',
  }).run();
}

// ── Node selection ─────────────────────────────────────────────────
function selectNode(id, scrollToIt) {
  selectedId = id;
  cy.elements().removeClass('selected dimmed highlighted');

  const node = cy.$('#'+id);
  node.addClass('selected');
  node.connectedEdges().addClass('highlighted');
  node.neighborhood().nodes().addClass('selected');
  cy.elements().not(node).not(node.connectedEdges()).not(node.neighborhood()).addClass('dimmed');

  if (scrollToIt) {
    cy.animate({ center: { eles: node }, zoom: Math.max(cy.zoom(), 0.7) }, { duration: 280 });
  }

  document.querySelectorAll('.layer-item').forEach(el =>
    el.classList.toggle('active', el.dataset.id === id));
  document.querySelector(`.layer-item[data-id="${id}"]`)
    ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });

  const nd = modelData?.nodes.find(n => n.id === id);
  if (nd) renderDetails(nd);

  // Refresh feature map panel if filtered to selected layer
  if (featureMaps && document.getElementById('fm-layer-select').value === '__selected__')
    renderSelectedFeatureMaps();

  // Pre-warm the feature map cache for this layer in the background
  if (featureMaps && featureMaps[id] && window._fmCache[id] === undefined)
    loadFeatureMaps(id);

  // Highlight neuron in neuron view
  neuronVC?.highlightLayer(id);
}

function deselect() {
  selectedId = null;
  cy.elements().removeClass('selected dimmed highlighted attr-hot attr-path');
  document.querySelectorAll('.layer-item').forEach(e => e.classList.remove('active'));
  document.getElementById('details-placeholder').style.display = '';
  document.getElementById('details-content').style.display = 'none';
}

// ── Details panel ──────────────────────────────────────────────────
function renderDetails(node) {
  const c = catColor(node.category);
  document.getElementById('details-placeholder').style.display = 'none';
  const wrap = document.getElementById('details-content');
  wrap.style.display = 'block';

  // Activation energy bar (if inference ran)
  let energyHtml = '';
  if (featureMaps && featureMaps[node.id]) {
    const stats  = featureMaps[node.id].stats;
    const energy = Math.min(Math.abs(stats.mean) / 2, 1);  // rough normalise to [0,1]
    const pct    = Math.round(energy * 100);
    energyHtml = `
      <div class="detail-section">
        <div class="detail-section-title">Activation Energy</div>
        <div class="energy-bar-wrap">
          <div class="energy-bar-bg">
            <div class="energy-bar-fg" style="width:${pct}%;background:${energyColor(energy)}"></div>
          </div>
          <div class="energy-label">mean |act| = ${stats.mean.toFixed(5)} &nbsp;·&nbsp; std = ${stats.std.toFixed(5)}</div>
        </div>
      </div>`;
  }

  // Attribution importance (if attribution ran)
  let attrHtml = '';
  if (attribution && attribution[node.id]) {
    const imp  = attribution[node.id].importance;
    const norm = Math.min(imp / 0.5, 1);   // rough normalise
    const pct  = Math.round(norm * 100);
    attrHtml = `
      <div class="detail-section">
        <div class="detail-section-title">Decision Importance</div>
        <div class="energy-bar-wrap">
          <div class="energy-bar-bg">
            <div class="energy-bar-fg" style="width:${pct}%;background:#ffdd00"></div>
          </div>
          <div class="energy-label">gradient × activation = ${imp.toExponential(3)}</div>
        </div>
      </div>`;
  }

  // Kids mode extras
  const analogy   = (typeof getAnalogy === 'function')        ? getAnalogy(node.layer_type)     : null;
  const fact      = (typeof getLayerFact === 'function')       ? getLayerFact(node.layer_type)   : null;
  const stars     = (typeof getComplexityStars === 'function') ? getComplexityStars(node.total_params) : 0;
  const starsHtml = stars ? `<div class="star-rating">${(typeof renderStars === 'function') ? renderStars(stars) : ''}</div>` : '';
  const flopsInfo = (typeof getLayerFlops === 'function')      ? getLayerFlops(node.id)          : null;
  const sparsity  = (typeof getActivationSparsity === 'function') ? getActivationSparsity(node.id) : null;
  const deadInfo  = (typeof getDeadNeurons === 'function')     ? getDeadNeurons(node.id)         : null;

  const proHtml = `
    ${flopsInfo ? section('Compute', [
      row('FLOPs',    `<span class="flop-pill">⚡ ${flopsInfo.flops > 1e9 ? (flopsInfo.flops/1e9).toFixed(2)+'G' : flopsInfo.flops > 1e6 ? (flopsInfo.flops/1e6).toFixed(1)+'M' : flopsInfo.flops.toLocaleString()}</span>`),
      row('Memory',   `${(flopsInfo.memory_bytes/1024/1024).toFixed(2)} MB`),
      flopsInfo.receptive_field ? row('Receptive Field', `${flopsInfo.receptive_field}px`) : '',
    ].filter(Boolean)) : ''}
    ${sparsity ? section('Sparsity', [
      row('Activation', `<span class="sparsity-pill" data-level="${sparsity.label}">${sparsity.pct}% sparse</span>`),
      deadInfo ? row('Dead neurons', `${deadInfo.count}/${deadInfo.total} (${deadInfo.pct}%)`) : '',
    ].filter(Boolean)) : ''}
    <div class="detail-section">
      <div class="detail-section-title">Complexity ${starsHtml}</div>
      <div class="detail-row"><span class="detail-key">Category</span><span class="detail-val" style="color:${c}">${(CAT[node.category]||CAT.other).label}</span></div>
    </div>
    ${analogy && window._kidsModeActive ? `<div class="detail-section">
      <div class="detail-section-title">🎓 Plain English</div>
      <div style="font-size:12px;color:var(--text-secondary);line-height:1.6;padding:4px 0">${analogy.desc}</div>
    </div>` : ''}
    ${fact && window._kidsModeActive ? `<div class="detail-section">
      <div class="detail-section-title">💡 Fun Fact</div>
      <div style="font-size:11px;color:var(--text-muted);line-height:1.6;padding:4px 0">
        Invented in <strong style="color:var(--accent)">${fact.year}</strong> · Used in <em>${fact.model}</em><br>${fact.fact}
      </div>
    </div>` : ''}`;

  wrap.innerHTML = `
    <div id="detail-header">
      <div id="detail-type-badge" style="background:${c}22;color:${c};border:1px solid ${c}44">${node.layer_type}</div>
      <div id="detail-name">${analogy && window._kidsModeActive ? analogy.name : node.name}</div>
    </div>
    ${section('Shapes', [
      ...node.input_shapes.map((s,i)  => row('Input' +(node.input_shapes.length>1?` ${i}`:''), shapeTag(s))),
      ...node.output_shapes.map((s,i) => row('Output'+(node.output_shapes.length>1?` ${i}`:''), shapeTag(s))),
    ])}
    ${section('Parameters', [
      row('Total',      fmtFull(node.total_params)),
      row('Trainable',  fmtFull(node.trainable_params)),
      row('Frozen',     fmtFull(node.total_params - node.trainable_params)),
      window._kidsModeActive ? row('In plain terms', (typeof getSillyMetric==='function') ? getSillyMetric(node.total_params) : '') : '',
    ].filter(Boolean))}
    ${node.activation ? section('Activation', [`<div class="detail-row"><span class="activation-tag">${node.activation}</span></div>`]) : ''}
    ${detailsSection(node.details)}
    ${energyHtml}
    ${attrHtml}
    ${proHtml}
    <div class="detail-section" style="margin-top:8px">
      <div class="detail-section-title">Actions</div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;padding-top:4px">
        <button id="copy-json-btn-${node.id}" style="padding:3px 9px;background:var(--bg-3);border:1px solid var(--border);border-radius:var(--r);color:var(--text-secondary);font-size:10px;cursor:pointer">⎘ Copy JSON</button>
        <button onclick="document.getElementById('btn-neuron-view').click();selectNode('${node.id}',false)" style="padding:3px 9px;background:var(--bg-3);border:1px solid var(--border);border-radius:var(--r);color:var(--text-secondary);font-size:10px;cursor:pointer">🧠 Neuron View</button>
      </div>
    </div>
  `;
  // Attach copy handler safely (avoids JSON-in-onclick quoting issues)
  setTimeout(() => {
    const btn = document.getElementById(`copy-json-btn-${node.id}`);
    if (btn) btn.onclick = () => (typeof copyLayerJSON === 'function') && copyLayerJSON(node);
  }, 0);

  // After rendering, draw weight histogram if stats are available
  if (window._weightStatsCache?.[node.id]) {
    const histWrap = document.createElement('div');
    histWrap.className = 'detail-section';
    histWrap.innerHTML = `<div class="detail-section-title">Weight Distribution</div>
      <div class="weight-histogram-wrap">
        <canvas class="histogram-canvas" id="hist-canvas-${node.id}"></canvas>
        <div class="histogram-stats">L1: ${window._weightStatsCache[node.id].norm_l1?.toFixed(4)}  L2: ${window._weightStatsCache[node.id].norm_l2?.toFixed(4)}  sparsity: ${(window._weightStatsCache[node.id].sparsity*100).toFixed(1)}%</div>
      </div>`;
    wrap.appendChild(histWrap);
    setTimeout(() => {
      const c = document.getElementById(`hist-canvas-${node.id}`);
      if (c && typeof drawWeightHistogram === 'function') drawWeightHistogram(node.id, c);
    }, 50);
  }
}

function detailsSection(d) {
  if (!d || !Object.keys(d).length) return '';
  const labels = {
    kernel_size:'Kernel size', stride:'Stride', strides:'Strides',
    padding:'Padding', dilation:'Dilation', groups:'Groups',
    in_channels:'In channels', out_channels:'Out channels',
    in_features:'In features', out_features:'Out features',
    num_features:'Features', eps:'Epsilon', momentum:'Momentum',
    num_heads:'Heads', embed_dim:'Embed dim', p:'Dropout p',
    filters:'Filters', units:'Units', pool_size:'Pool size',
  };
  const rows = Object.entries(labels)
    .filter(([k]) => k in d && d[k] !== null && d[k] !== undefined)
    .map(([k, lbl]) => row(lbl, fmtVal(d[k])));
  return rows.length ? section('Architecture', rows) : '';
}

function section(title, rows) {
  if (!rows.length) return '';
  return `<div class="detail-section">
    <div class="detail-section-title">${title}</div>
    ${rows.join('')}
  </div>`;
}
function row(k, v) {
  return `<div class="detail-row"><span class="detail-key">${k}</span><span class="detail-val">${v}</span></div>`;
}
function shapeTag(s) {
  if (!s?.length) return '<span class="detail-val">—</span>';
  return `<span class="detail-val shape-tag">[${s.join(' × ')}]</span>`;
}
function fmtFull(n) {
  return `${fmt(n)} <span class="detail-key">(${n.toLocaleString()})</span>`;
}
function fmtVal(v) {
  if (Array.isArray(v)) return `[${v.join(', ')}]`;
  if (typeof v === 'number') return v.toLocaleString(undefined, { maximumFractionDigits: 6 });
  return String(v);
}
function shortName(n) { return n.split('.').pop(); }

// ── Legend ─────────────────────────────────────────────────────────
function buildLegend() {
  const el = document.getElementById('legend');
  Object.entries(CAT).forEach(([cat, {color, label}]) => {
    el.innerHTML += `<div class="legend-item">
      <div class="legend-dot" style="background:${color}"></div>
      <span>${label}</span></div>`;
  });
}

// ── Bottom bar ──────────────────────────────────────────────────────
function toggleBottom() {
  bottomOpen = !bottomOpen;
  document.body.classList.toggle('bottom-open', bottomOpen);
  document.getElementById('bottom-toggle-label').textContent =
    (bottomOpen ? '▼' : '▲') + '  Image Inference & Activation Path';
}

// ── Drag / drop ─────────────────────────────────────────────────────
function handleDrop(e) {
  e.preventDefault();
  e.currentTarget.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f?.type.startsWith('image/')) uploadImage(f);
  else showToast('Please drop an image file.');
}
function handleFileInput(e) {
  const f = e.target.files[0];
  if (f) uploadImage(f);
}

async function uploadImage(file) {
  if (!bottomOpen) toggleBottom();
  attribution = null;   // clear old attribution

  const zone = document.getElementById('drop-zone');
  zone.innerHTML = `<div class="spinner"></div><div id="drop-text">Running inference…</div>`;

  const reader = new FileReader();
  reader.onload = async ev => {
    const src = ev.target.result;
    document.getElementById('inference-preview').src = src;
    document.getElementById('inference-filename').textContent = file.name;
    document.getElementById('inference-pred').textContent = '';

    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/inference', { method: 'POST', body: fd });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      featureMaps = data.feature_maps;
      window._fmCache = {};   // clear stale image cache for new inference run

      // Populate fm-layer-select
      const sel = document.getElementById('fm-layer-select');
      while (sel.options.length > 2) sel.remove(2);
      modelData?.nodes.forEach(n => {
        if (featureMaps[n.id]) {
          const o = document.createElement('option');
          o.value = n.id;
          o.textContent = `${n.layer_type} — ${shortName(n.name)}`;
          sel.appendChild(o);
        }
      });

      zone.style.display = 'none';
      document.getElementById('inference-results').style.display = 'flex';
      renderSelectedFeatureMaps();
      applyActivationOverlay();   // colour arch-view nodes by activation energy (uses stats only)

      // Auto-fetch weight paths using activation energies (no attribution needed)
      // This immediately lights up all paths based on weight magnitudes × feature energy
      fetchAndDrawPaths().catch(() => {});
      showToast('✓ Inference done — all activation paths lit! Click "Light up path" for gradient attribution.');
    } catch (err) {
      showToast('Inference failed: ' + err.message);
      resetDropZone();
    }
  };
  reader.readAsDataURL(file);
}

// ── Activation overlay on arch view ───────────────────────────────
function applyActivationOverlay() {
  if (!featureMaps || !cy) return;

  // Compute global max energy for normalisation
  let maxE = 0;
  Object.values(featureMaps).forEach(fm => {
    const e = Math.abs(fm.stats?.mean || 0);
    if (e > maxE) maxE = e;
  });
  if (maxE === 0) return;

  cy.nodes().forEach(node => {
    const fm = featureMaps[node.id()];
    if (!fm) return;
    const norm = Math.min(Math.abs(fm.stats.mean) / maxE, 1);
    const col  = energyColor(norm);
    node.style({ 'background-color': col, 'background-opacity': 0.75 + norm * 0.25 });
  });

  // Update sidebar energy bars
  if (!document.getElementById('layer-list').querySelector('.layer-energy-bar')) {
    document.querySelectorAll('.layer-item').forEach(el => {
      const bar = document.createElement('div');
      bar.className = 'layer-energy-bar';
      el.appendChild(bar);
    });
  }
  document.querySelectorAll('.layer-item').forEach(el => {
    const fm = featureMaps[el.dataset.id];
    const bar = el.querySelector('.layer-energy-bar');
    if (!fm || !bar) return;
    const norm = Math.min(Math.abs(fm.stats.mean) / maxE, 1);
    bar.style.width = `${Math.round(norm * 100)}%`;
    bar.style.background = energyColor(norm);
  });

  // Update details panel if a node is selected
  if (selectedId) {
    const nd = modelData?.nodes.find(n => n.id === selectedId);
    if (nd) renderDetails(nd);
  }

  // Tell neuron view to refresh colours
  neuronVC?.draw();
}

// ── Attribution / decision path ────────────────────────────────────
async function runAttribution() {
  const btn = document.getElementById('btn-run-attribution');
  const preview = document.getElementById('inference-preview');
  if (!preview.src || preview.src.endsWith('undefined')) {
    showToast('Run inference first by dropping an image.');
    return;
  }
  btn.disabled = true;
  btn.textContent = '⏳ Computing…';

  try {
    const blob = await (await fetch(preview.src)).blob();
    const fd   = new FormData();
    fd.append('file', blob, 'image.png');
    const res = await fetch('/api/attribution', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    attribution = data.attribution;
    applyAttributionOverlay();
    document.getElementById('neuron-mode-label').textContent = '✦ Decision path active — hot nodes contributed most';
    neuronVC?.draw();
    showToast('✦ Decision path lit up!');
  } catch (err) {
    showToast('Attribution failed: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '✦ Light up decision path';
  }
}

function applyAttributionOverlay() {
  if (!attribution || !cy) return;

  // Normalise importance scores
  let maxI = 0;
  Object.values(attribution).forEach(a => { if (a.importance > maxI) maxI = a.importance; });
  if (maxI === 0) return;

  cy.nodes().removeClass('attr-hot');
  cy.edges().removeClass('attr-path');

  // Top 40% of layers form the "hot path"
  const threshold = maxI * 0.4;
  const hotIds = new Set();

  cy.nodes().forEach(node => {
    const a = attribution[node.id()];
    if (!a) return;
    const norm = a.importance / maxI;
    // Blend original cat colour toward yellow based on importance
    const col = blendColor(catColor(modelData.nodes.find(n=>n.id===node.id())?.category||'other'), '#ffdd00', norm);
    node.style({ 'background-color': col, 'background-opacity': 0.75 + norm * 0.25 });
    if (a.importance >= threshold) hotIds.add(node.id());
  });

  cy.nodes().forEach(n => { if (hotIds.has(n.id())) n.addClass('attr-hot'); });

  // Highlight edges connecting hot nodes
  cy.edges().forEach(e => {
    if (hotIds.has(e.source().id()) && hotIds.has(e.target().id()))
      e.addClass('attr-path');
  });

  if (selectedId) {
    const nd = modelData?.nodes.find(n => n.id === selectedId);
    if (nd) renderDetails(nd);
  }
}

// ── Feature maps panel ─────────────────────────────────────────────
function renderSelectedFeatureMaps() {
  if (!featureMaps || !modelData) return;
  const sel  = document.getElementById('fm-layer-select').value;
  const grid = document.getElementById('fm-grid');
  grid.innerHTML = '';

  let nodes = [];
  if      (sel === '__all__')      nodes = modelData.nodes.filter(n => featureMaps[n.id]);
  else if (sel === '__selected__') nodes = [modelData.nodes.find(n => n.id === selectedId)].filter(Boolean);
  else                             nodes = [modelData.nodes.find(n => n.id === sel)].filter(Boolean);

  if (!nodes.length) {
    grid.innerHTML = `<p style="color:var(--text-muted);font-size:12px;padding:10px">No feature maps for selection.</p>`;
    return;
  }

  nodes.forEach(node => {
    const fm = featureMaps[node.id];
    if (!fm) return;
    const c = catColor(node.category);
    const card = document.createElement('div');
    card.className = 'fm-card';
    card.id = `fm-card-${node.id}`;
    card.style.borderTopColor = c;
    const s = fm.stats || {};

    card.innerHTML = `
      <div class="fm-card-title" style="color:${c}" title="${node.name}">${node.layer_type} — ${shortName(node.name)}</div>
      <div class="fm-stats">shape: [${(fm.shape||[]).join('×')}]</div>
      <div class="fm-maps" id="fmmaps-${node.id}">
        <button class="load-maps-btn" onclick="loadFeatureMaps('${node.id}')">⚡ Load maps</button>
      </div>
      <div class="fm-stats">min ${s.min}  max ${s.max}  μ ${s.mean}  σ ${s.std}</div>`;
    grid.appendChild(card);

    // Auto-load: if already cached, or if it's a single-layer selection
    if (window._fmCache[node.id] !== undefined) {
      _renderMapsInCard(node.id, window._fmCache[node.id]);
    } else if (nodes.length === 1) {
      loadFeatureMaps(node.id);
    }
  });
}

async function loadFeatureMaps(layerId) {
  // Already cached — render immediately
  if (window._fmCache[layerId] !== undefined) {
    _renderMapsInCard(layerId, window._fmCache[layerId]);
    return;
  }

  // Show spinner while fetching
  const container = document.getElementById(`fmmaps-${layerId}`);
  if (container) container.innerHTML = '<div class="spinner" style="width:18px;height:18px;margin:6px auto"></div>';

  try {
    const res = await fetch(`/api/feature_map/${layerId}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    window._fmCache[layerId] = data.maps || [];
    _renderMapsInCard(layerId, window._fmCache[layerId]);
  } catch (e) {
    const el = document.getElementById(`fmmaps-${layerId}`);
    if (el) el.innerHTML = `<span style="font-size:10px;color:var(--text-muted)">Maps unavailable</span>`;
  }
}

function _renderMapsInCard(layerId, maps) {
  const container = document.getElementById(`fmmaps-${layerId}`);
  if (!container) return;
  if (!maps || !maps.length) {
    container.innerHTML = '<span style="font-size:10px;color:var(--text-muted)">No spatial maps</span>';
    return;
  }
  container.innerHTML = maps.map(b64 =>
    `<img src="data:image/png;base64,${b64}" title="Click to enlarge" onclick="openLightbox(this.src)" style="cursor:zoom-in">`
  ).join('');
}

function clearInference() {
  featureMaps = null;
  attribution = null;
  window._fmCache = {};
  document.getElementById('inference-results').style.display = 'none';
  resetDropZone();
  // Restore original node colours
  cy?.nodes().forEach(node => {
    const nd = modelData?.nodes.find(n => n.id === node.id());
    if (nd) node.style({ 'background-color': catColor(nd.category), 'background-opacity': 0.85 });
  });
  cy?.nodes().removeClass('attr-hot');
  cy?.edges().removeClass('attr-path dimmed highlighted');
  document.querySelectorAll('.layer-energy-bar').forEach(b => b.remove());
  document.getElementById('neuron-mode-label').textContent = 'Drop an image below to light up active paths';
  neuronVC?.draw();
}

function resetDropZone() {
  const zone = document.getElementById('drop-zone');
  zone.style.display = '';
  zone.innerHTML = `
    <input type="file" id="file-input" accept="image/*" style="display:none" onchange="handleFileInput(event)"/>
    <div id="drop-icon">🖼</div>
    <div id="drop-text">Drop an image or click to browse</div>
    <div id="drop-subtext">Runs forward pass → feature maps + gradient attribution path</div>`;
  zone.onclick = () => document.getElementById('file-input').click();
}

// ── Colour helpers ─────────────────────────────────────────────────
function energyColor(t) {           // t in [0,1] → cool blue → hot red
  t = Math.max(0, Math.min(1, t));
  if (t < 0.25) {
    return lerpRGB([63,114,175], [72,187,120], t*4);
  } else if (t < 0.5) {
    return lerpRGB([72,187,120], [237,211,54], (t-0.25)*4);
  } else if (t < 0.75) {
    return lerpRGB([237,211,54], [237,137,54], (t-0.5)*4);
  } else {
    return lerpRGB([237,137,54], [220,53,53], (t-0.75)*4);
  }
}
function lerpRGB(a, b, t) {
  const r = Math.round(a[0] + (b[0]-a[0])*t);
  const g = Math.round(a[1] + (b[1]-a[1])*t);
  const bl= Math.round(a[2] + (b[2]-a[2])*t);
  return `rgb(${r},${g},${bl})`;
}
function blendColor(hex1, hex2, t) {
  const a = hexToRgb(hex1), b = hexToRgb(hex2);
  return lerpRGB(a, b, t);
}
function hexToRgb(hex) {
  hex = hex.replace('#','');
  return [parseInt(hex.slice(0,2),16), parseInt(hex.slice(2,4),16), parseInt(hex.slice(4,6),16)];
}

// ── Lightbox ───────────────────────────────────────────────────────
function openLightbox(src) {
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').classList.add('open');
}
function closeLightbox() { document.getElementById('lightbox').classList.remove('open'); }

// ── Toast ──────────────────────────────────────────────────────────
let _toastTimer;
function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

// ── Tooltip ────────────────────────────────────────────────────────
function injectTooltip() {
  const el = document.createElement('div');
  el.id = 'neuron-tooltip';
  document.body.appendChild(el);
}
function showTip(x, y, html) {
  const el = document.getElementById('neuron-tooltip');
  el.innerHTML = html;
  el.style.display = 'block';
  el.style.left = (x + 14) + 'px';
  el.style.top  = (y - 10) + 'px';
}
function hideTip() { document.getElementById('neuron-tooltip').style.display = 'none'; }

// ════════════════════════════════════════════════════════════════════
//  NEURON VIEW  (Canvas renderer — performant edition)
//
//  Strategy:
//  • Pre-render the static layer skeleton to an offscreen canvas once.
//  • On data change (activation/attribution) re-render neurons to a
//    second offscreen canvas and composite both.
//  • On mousemove only overdraw the hover highlight — no full redraw.
//  • requestAnimationFrame gates every paint — no duplicate frames.
//  • Edges drawn as smooth bezier fans, NOT O(n²) per-neuron lines.
// ════════════════════════════════════════════════════════════════════

class NeuronViewCanvas {
  constructor() {
    this.canvas = document.getElementById('neuron-canvas');
    this.ctx    = this.canvas.getContext('2d');

    // No neuron cap — all neurons are always shown.
    // gapScale multiplies the adaptive gap (1=auto-fit, 2=2× taller, etc.)
    this.gapScale   = 1;
    this.filterMode = 'major';

    this.hoveredNeuron = null;
    this._layers  = [];
    this._layout  = [];
    this._raf     = null;       // pending animation frame id
    this._dirty   = true;       // needs full re-render
    this._offBase = null;       // pre-rendered skeleton (OffscreenCanvas)
    this._offData = null;       // pre-rendered neuron colours

    this._build();
    this._sched();

    // Throttled mousemove (max once per 40 ms ≈ 25 fps)
    let _mmTimer = null;
    this.canvas.addEventListener('mousemove', e => {
      if (_mmTimer) return;
      _mmTimer = setTimeout(() => { _mmTimer = null; this._onMouseMove(e); }, 40);
    });
    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredNeuron = null; hideTip(); this._sched();
    });
    this.canvas.addEventListener('click', e => this._onClick(e));
  }

  // ── Schedule a single RAF paint ─────────────────────────────────
  _sched(full = false) {
    if (full) this._dirty = true;
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      this._paint();
    });
  }

  // ── Layer selection ──────────────────────────────────────────────
  _selectLayers() {
    if (!modelData) return [];
    const cats = {
      all:    ['conv','linear','pool','upsample','merge','other','activation'],
      conv:   ['conv'],
      linear: ['linear'],
      major:  ['conv','linear','pool','merge'],
    };
    const allowed = new Set(cats[this.filterMode] || cats.major);
    // For large networks, sample every Nth layer to keep columns manageable
    const raw = modelData.nodes.filter(n => allowed.has(n.category));
    const MAX_COLS = 60;
    if (raw.length <= MAX_COLS) return raw;
    const step = Math.ceil(raw.length / MAX_COLS);
    return raw.filter((_, i) => i % step === 0 || i === raw.length - 1);
  }

  _build() {
    this._layers = this._selectLayers();
    this._dirty  = true;
    this._offBase = null;
    this._offData = null;
  }

  // ── Layout (pure geometry, no canvas side-effects) ───────────────
  _computeLayout() {
    const layers  = this._layers;
    if (!layers.length) return [];

    // True neuron counts — NO cap. Show every neuron.
    const counts = layers.map(l => this._neuronCount(l));
    const maxN   = Math.max(...counts, 1);

    // Adaptive gap so all neurons fit — scaled by gapScale slider
    const BUDGET      = Math.max(600, window.innerHeight * 0.65);
    const NEURON_GAP  = Math.max(4, Math.min(24, (BUDGET / maxN) * (this.gapScale || 1)));
    const NEURON_R    = Math.max(2, Math.min(5, NEURON_GAP * 0.38));

    // Column width scales with neuron radius for readability
    const COL_W   = Math.max(60, NEURON_R * 18 + 30);
    const PAD_TOP = 44;
    const PAD_LEFT= 18;

    const totalH = PAD_TOP + maxN * NEURON_GAP + 32;
    const totalW = PAD_LEFT + layers.length * COL_W + PAD_LEFT;

    this.canvas.width  = Math.max(totalW, 200);
    this.canvas.height = Math.max(totalH, 200);
    this._neuronR = NEURON_R;

    return layers.map((layer, i) => {
      const nCount = counts[i];
      const x      = PAD_LEFT + i * COL_W + COL_W / 2;
      const colH   = nCount * NEURON_GAP;
      const startY = PAD_TOP + (maxN * NEURON_GAP - colH) / 2;
      const neurons = Array.from({ length: nCount }, (_, j) => ({
        x, y: startY + j * NEURON_GAP + NEURON_GAP / 2,
        idx: j, layer,
        hue: Math.round((j / Math.max(nCount - 1, 1)) * 300),  // 0–300° HSL
      }));
      return { layer, x, neurons, colIdx: i, nCount };
    });
  }

  _neuronCount(layer) {
    const d = layer.details || {};
    if (d.out_channels && d.out_channels > 0) return d.out_channels;
    if (d.out_features && d.out_features > 0) return d.out_features;
    if (layer.output_shapes?.[0]) {
      const s = layer.output_shapes[0].filter(v => v > 0);
      if (s.length >= 2) return s[1];          // [B, C, ...] → C
    }
    return 8;
  }

  // ── Energy helpers ───────────────────────────────────────────────
  _globalMaxImportance() {
    if (!attribution) return 1;
    return Math.max(...Object.values(attribution).map(a => a.importance), 1e-9);
  }
  _globalMaxEnergy() {
    if (!featureMaps) return 1;
    return Math.max(...Object.values(featureMaps).map(fm => Math.abs(fm.stats?.mean || 0)), 1e-9);
  }

  _getLayerEnergy(layerId) {
    if (attribution?.[layerId])
      return Math.min(attribution[layerId].importance / this._globalMaxImportance(), 1);
    if (featureMaps?.[layerId])
      return Math.min(Math.abs(featureMaps[layerId].stats?.mean || 0) / this._globalMaxEnergy(), 1);
    return 0;
  }

  _getNeuronEnergy(layerId, idx) {
    if (attribution?.[layerId]) {
      const s = attribution[layerId].channel_scores;
      if (s?.length > idx) {
        const mx = Math.max(...s, 1e-9);
        return Math.min(s[idx] / mx, 1);
      }
      return this._getLayerEnergy(layerId);
    }
    if (featureMaps?.[layerId])
      return this._getLayerEnergy(layerId);   // per-channel not available from just stats
    return 0;
  }

  // ── Master paint ─────────────────────────────────────────────────
  _paint() {
    if (this._dirty) {
      this._layout  = this._computeLayout();
      this._offBase = this._renderBase();
      this._offData = this._renderNeurons();
      this._dirty   = false;
    }
    // Composite onto the visible canvas
    const ctx = this.ctx;
    const W = this.canvas.width, H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (this._offBase) ctx.drawImage(this._offBase, 0, 0);
    if (this._offData) ctx.drawImage(this._offData, 0, 0);
    // Hover highlight on top (cheap)
    if (this.hoveredNeuron) this._paintHover(ctx);
  }

  // ── Offscreen: static skeleton (background + edges + labels) ─────
  _renderBase() {
    const layout = this._layout;
    const W = this.canvas.width, H = this.canvas.height;
    const off = new OffscreenCanvas(W, H);
    const ctx = off.getContext('2d');

    // Background
    ctx.fillStyle = '#0c0f18';
    ctx.fillRect(0, 0, W, H);

    if (!layout.length) {
      ctx.fillStyle = '#445066';
      ctx.font = '13px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('No layers to display — try changing the filter', W/2, H/2);
      return off;
    }

    const hasData = !!(featureMaps || attribution);
    const R = this._neuronR || 4;

    // ── Edges: distinct HSL color per source channel ─────────────────
    // For large layers batch by hue bucket (360°/18 = 20° buckets → 18 batches max)
    // so we avoid one ctx.stroke() per neuron when there are hundreds.
    const HUE_BUCKETS = 18;
    for (let i = 0; i < layout.length - 1; i++) {
      const src = layout[i], dst = layout[i+1];
      const srcN = src.neurons, dstN = dst.neurons;
      const edgeE = (this._getLayerEnergy(src.layer.id) + this._getLayerEnergy(dst.layer.id)) / 2;
      const alpha = hasData ? Math.max(0.06, 0.04 + edgeE * 0.18) : 0.07;
      const lw    = hasData ? Math.max(0.3, 0.3 + edgeE * 0.5)   : 0.3;

      // Group srcN by hue bucket
      const buckets = Array.from({ length: HUE_BUCKETS }, () => []);
      srcN.forEach(sn => {
        const bucket = Math.floor(sn.hue / (360 / HUE_BUCKETS)) % HUE_BUCKETS;
        buckets[bucket].push(sn);
      });

      ctx.lineWidth   = lw;
      ctx.globalAlpha = alpha;

      buckets.forEach((group, bi) => {
        if (!group.length) return;
        const hue = Math.round(bi * (360 / HUE_BUCKETS));
        ctx.strokeStyle = `hsl(${hue},70%,58%)`;
        ctx.beginPath();
        group.forEach(sn => {
          // Map src neuron → proportional dst neuron (+ wrapped neighbour)
          const dstIdx = Math.round(sn.idx * dstN.length / srcN.length) % dstN.length;
          const dn = dstN[dstIdx];
          if (!dn) return;
          const mx = (sn.x + dn.x) / 2;
          ctx.moveTo(sn.x + R, sn.y);
          ctx.bezierCurveTo(mx, sn.y, mx, dn.y, dn.x - R, dn.y);
        });
        ctx.stroke();
      });
      ctx.globalAlpha = 1;
    }

    // ── Labels
    layout.forEach(col => {
      const isSel = col.layer.id === selectedId;
      ctx.textAlign = 'center';
      ctx.font = `${isSel ? 700 : 500} 10px Inter, sans-serif`;
      ctx.fillStyle = isSel ? '#e2e8f0' : '#4a5568';
      ctx.fillText(col.layer.layer_type, col.x, 18);
      ctx.font = '8.5px Inter, sans-serif';
      ctx.fillStyle = isSel ? '#8a9ab8' : '#2c3752';
      ctx.fillText(shortName(col.layer.name), col.x, 30);

      // Neuron count label below column
      ctx.font = '8px Inter, sans-serif';
      ctx.fillStyle = '#2c3752';
      ctx.fillText(`${col.nCount}n`, col.x, (col.neurons[col.neurons.length-1]?.y || 0) + 14);
    });

    return off;
  }

  // ── Offscreen: neuron circles coloured by energy ─────────────────
  _renderNeurons() {
    const layout = this._layout;
    if (!layout.length) return null;
    const W = this.canvas.width, H = this.canvas.height;
    const off = new OffscreenCanvas(W, H);
    const ctx = off.getContext('2d');
    const hasData = !!(featureMaps || attribution);

    const R = this._neuronR || 4;
    layout.forEach(col => {
      const isSel = col.layer.id === selectedId;
      col.neurons.forEach(n => {
        const energy   = hasData ? this._getNeuronEnergy(col.layer.id, n.idx) : 0;
        // Use the neuron's own hue as base color; shift toward hot-white when energy is high
        const baseHsl  = `hsl(${n.hue},65%,55%)`;
        const drawCol  = hasData ? energyColor(energy) : baseHsl;
        const r        = hasData ? R + energy * R * 0.6 : R;

        // Glow for hot neurons (only top 30% — shadow is expensive)
        if (hasData && energy > 0.7) {
          ctx.save();
          ctx.shadowBlur  = 6 + energy * 10;
          ctx.shadowColor = drawCol;
          ctx.beginPath();
          ctx.arc(n.x, n.y, r, 0, Math.PI*2);
          ctx.fillStyle   = drawCol;
          ctx.globalAlpha = energy * 0.3;
          ctx.fill();
          ctx.restore();
        }

        // Fill
        ctx.beginPath();
        ctx.arc(n.x, n.y, r, 0, Math.PI*2);
        ctx.fillStyle   = drawCol;
        ctx.globalAlpha = hasData ? 0.5 + energy * 0.5 : 0.5;
        ctx.fill();

        // Border — only draw for selected layer or large-radius neurons (performance)
        if (isSel || r >= 4) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, r, 0, Math.PI*2);
          ctx.strokeStyle = isSel ? '#ffffff' : drawCol;
          ctx.lineWidth   = isSel ? 1.5 : 0.6;
          ctx.globalAlpha = isSel ? 0.9 : (hasData ? 0.25 + energy * 0.5 : 0.25);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      });
    });
    return off;
  }

  // ── Hover ring (composited on top, not pre-rendered) ─────────────
  _paintHover(ctx) {
    const n = this.hoveredNeuron;
    if (!n) return;
    const hasData = !!(featureMaps || attribution);
    const energy  = hasData ? this._getNeuronEnergy(n.layer.id, n.idx) : 0;
    const R = this._neuronR || 4;
    const r = (hasData ? R + energy * R * 0.6 : R) + 3;
    ctx.beginPath();
    ctx.arc(n.x, n.y, r, 0, Math.PI*2);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth   = 2;
    ctx.globalAlpha = 0.9;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // ── Public: called when activation data changes ──────────────────
  draw() { this._sched(true); }
  highlightLayer() { this._sched(true); }

  _onMouseMove(e) {
    const wrap = document.getElementById('neuron-canvas-wrap');
    const rect  = this.canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let found = null;
    outer: for (const col of this._layout) {
      for (const n of col.neurons) {
        const dx = mx - n.x, dy = my - n.y;
        const hr = (this._neuronR || 4) + 4;
        if (dx*dx + dy*dy <= hr*hr) { found = n; break outer; }
      }
    }

    const changed = found !== this.hoveredNeuron;
    this.hoveredNeuron = found;

    if (found) {
      const hasData = !!(featureMaps || attribution);
      const energy    = hasData ? this._getNeuronEnergy(found.layer.id, found.idx) : null;
      const attrScore = attribution?.[found.layer.id]?.channel_scores?.[found.idx];
      showTip(e.clientX, e.clientY, `
        <strong>${found.layer.layer_type}</strong><br>
        <span style="color:#8a9ab8">${found.layer.name}</span><br>
        Channel ${found.idx}
        ${energy !== null ? `<br>Activation: <strong>${energy.toFixed(4)}</strong>` : ''}
        ${attrScore !== undefined ? `<br>Attribution: <strong>${attrScore.toExponential(3)}</strong>` : ''}
      `);
    } else {
      hideTip();
    }

    if (changed) this._sched();  // only repaint if hover state changed
  }

  _onClick(e) {
    if (this.hoveredNeuron) {
      selectNode(this.hoveredNeuron.layer.id, true);
      setView('arch');
    }
  }

  scrollToStart() {
    document.getElementById('neuron-canvas-wrap').scrollLeft = 0;
  }
}

// ── Neuron view controls ───────────────────────────────────────────
// The slider now controls vertical scale (gap multiplier), not a neuron cap.
// All neurons in each layer are always shown.
function updateNeuronDensity(val) {
  document.getElementById('neuron-density-val').textContent = val + '×';
  if (neuronVC) { neuronVC.gapScale = parseFloat(val); neuronVC._build(); neuronVC._sched(true); }
}
function rebuildNeuronView() {
  const f = document.getElementById('neuron-filter').value;
  if (neuronVC) { neuronVC.filterMode = f; neuronVC._build(); neuronVC._sched(true); }
}

// ── Model drag-drop / upload ───────────────────────────────────────
function handleModelDrop(e) {
  e.preventDefault();
  document.getElementById('model-drop-zone').classList.remove('model-drag-over');
  const file = e.dataTransfer.files[0];
  if (file) _uploadNewModel(file);
}
function handleModelFileInput(e) {
  const file = e.target.files[0];
  if (file) _uploadNewModel(file);
  e.target.value = '';   // reset so same file can be re-dropped
}

async function _uploadNewModel(file) {
  const zone  = document.getElementById('model-drop-zone');
  const label = document.getElementById('model-drop-label');
  const icon  = document.getElementById('model-drop-icon');
  icon.textContent  = '⏳';
  label.textContent = 'Loading…';

  const fd = new FormData();
  fd.append('file', file, file.name);

  try {
    const res = await fetch('/api/upload_model', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    // Reset all state (including analysis caches so stale data isn't shown)
    featureMaps = null;
    attribution = null;
    selectedId  = null;
    window._fmCache             = {};
    window._weightConnections   = [];
    window._weightStatsCache    = null;
    window._flopsCache          = null;
    window._dtypeInfoCache      = null;

    // Re-init with new graph (same pipeline as initial load)
    modelData = data;
    renderHeader(data);
    renderSidebar(data.nodes);
    initCytoscape(data);
    if (neuronVC) { neuronVC._build(); neuronVC._sched(true); }

    // Pre-fetch analysis in background
    setTimeout(() => { fetchWeightStats(); fetchFlops(); fetchDtypeInfo(); }, 1500);

    icon.textContent  = '✓';
    label.textContent = data.model_name;
    showToast(`Model switched → ${data.model_name} (${data.framework})`);
    setTimeout(() => {
      icon.textContent  = '⊕';
      label.textContent = 'Drop model or click';
    }, 3000);
  } catch (err) {
    icon.textContent  = '✕';
    label.textContent = 'Load failed';
    showToast('Model load failed: ' + err.message);
    setTimeout(() => {
      icon.textContent  = '⊕';
      label.textContent = 'Drop model or click';
    }, 3000);
  }
}

// ── Math Function Modal ────────────────────────────────────────────
async function showMathFunction() {
  if (!modelData) { showToast('Load a model first'); return; }

  // Fetch from backend (or build client-side from modelData)
  let layers;
  try {
    const res = await fetch('/api/math_function');
    if (res.ok) {
      const d = await res.json();
      layers = d.layers;
    }
  } catch {}

  // Fallback: build client-side from modelData.nodes
  if (!layers) {
    layers = modelData.nodes.map(n => {
      const d = n.details || {};
      return {
        id: n.id, name: n.name, type: n.layer_type,
        expr: _clientMathExpr(n),
        in_shape: n.input_shapes?.[0] || [],
        out_shape: n.output_shapes?.[0] || [],
        params: n.total_params,
      };
    });
  }

  // Build the full composed function string
  const chain = layers.filter(l => l.expr && l.expr !== 'h = f(x)');
  const composedFn = chain.map((l, i) => `  ${i===0?'x₀':'x'}→[${l.type}]→ ${l.expr}`).join('\n');
  const fullText    = `f(x) = ${chain.map(l=>l.type).join(' → ')}\n\nLayer-by-layer:\n${composedFn}`;

  const existing = document.getElementById('math-modal');
  if (existing) existing.remove();

  const modal = document.createElement('div');
  modal.id = 'math-modal';
  modal.className = 'report-modal-overlay';
  modal.innerHTML = `
    <div class="report-modal-inner" style="max-width:720px;max-height:80vh">
      <div class="report-modal-header">
        <span>∑ Mathematical Function Chain — ${modelData.model_name}</span>
        <div style="display:flex;gap:8px">
          <button onclick="navigator.clipboard.writeText(document.getElementById('math-content').textContent);showToast('Copied ✓')" title="Copy all">⎘ Copy All</button>
          <button onclick="document.getElementById('math-modal').remove()">✕</button>
        </div>
      </div>
      <div style="overflow-y:auto;max-height:calc(80vh - 60px);padding:16px">
        <div style="font-size:11px;color:var(--text-muted);margin-bottom:12px">
          Full pipeline: <strong style="color:var(--accent)">${chain.length}</strong> mathematical operations, 
          <strong style="color:var(--accent)">${modelData.total_params?.toLocaleString()}</strong> learnable parameters
        </div>
        <pre id="math-content" style="font-size:11px;line-height:1.8;color:var(--text-secondary);white-space:pre-wrap;word-break:break-word">${_escapeMathHtml(layers)}</pre>
      </div>
    </div>`;
  modal.onclick = e => { if (e.target === modal) modal.remove(); };
  document.body.appendChild(modal);
}

function _clientMathExpr(node) {
  const d = node.details || {};
  const t = node.layer_type;
  const oc = d.out_channels || d.out_features || '?';
  const ic = d.in_channels  || d.in_features  || '?';
  const k  = Array.isArray(d.kernel_size) ? d.kernel_size.join('×') : (d.kernel_size || '?');
  if (t === 'Conv2d' || t === 'Conv1d') return `h = W[${oc}×${ic}×${k}] ⊛ x  +  b[${oc}]`;
  if (t === 'ConvTranspose2d')           return `h = Wᵀ[${oc}×${ic}×${k}] ⊛ x  +  b[${oc}]`;
  if (t === 'Linear')                    return `h = W[${oc}×${ic}] · x  +  b[${oc}]`;
  if (t === 'BatchNorm2d' || t === 'BatchNorm1d') return `h = γ·(x−μ)/√(σ²+${d.eps||1e-5})  +  β`;
  if (t === 'LayerNorm')                 return `h = γ·(x−μ)/√(σ²+ε)  +  β`;
  if (t === 'ReLU')                      return `h = max(0, x)`;
  if (t === 'LeakyReLU')                 return `h = x≥0 ? x : ${d.negative_slope||0.01}·x`;
  if (t === 'SiLU' || t === 'Swish')    return `h = x · σ(x)`;
  if (t === 'GELU')                      return `h = x · Φ(x)`;
  if (t === 'Sigmoid')                   return `h = 1 / (1 + e⁻ˣ)`;
  if (t === 'Tanh')                      return `h = tanh(x)`;
  if (t === 'Softmax')                   return `h_i = eˣⁱ / Σⱼ eˣʲ`;
  if (t === 'MaxPool2d')                 return `h = max_{${k}} window`;
  if (t === 'AvgPool2d')                 return `h = mean_{${k}} window`;
  if (t === 'AdaptiveAvgPool2d')         return `h = global avg-pool → ${d.output_size||'?'}`;
  if (t === 'Dropout')                   return `h = x · Bernoulli(1−${d.p||0.5}) / (1−${d.p||0.5})`;
  if (t === 'MultiheadAttention')        return `h = softmax(QKᵀ/√d_k)·V  [${d.num_heads||'?'} heads]`;
  return `h = f(x)`;
}

function _escapeMathHtml(layers) {
  return layers.map((l, i) => {
    const shape_in  = l.in_shape?.length  ? `[${l.in_shape.join('×')}]`  : '';
    const shape_out = l.out_shape?.length ? `[${l.out_shape.join('×')}]` : '';
    const params    = l.params > 0 ? ` {${l.params.toLocaleString()} params}` : '';
    return `L${String(i+1).padStart(3,'0')}  ${l.type.padEnd(20)} ${l.expr}\n       in=${shape_in} → out=${shape_out}${params}`;
  }).join('\n\n').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
