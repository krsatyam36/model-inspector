'use strict';
/* ═══════════════════════════════════════════════════════════
   Kids / Beginner Features — makes ML fun and understandable
═══════════════════════════════════════════════════════════ */

// ── Layer analogies ───────────────────────────────────────────────
const LAYER_ANALOGIES = {
  Conv2d:              { name:'🔍 Pattern Detective',    desc:'Looks at tiny patches of the image to find shapes & edges — like finding Waldo!' },
  Conv1d:              { name:'🎵 Pattern Listener',     desc:'Detects patterns in sequences, like finding the beat in music.' },
  Conv3d:              { name:'🎥 Video Detective',      desc:'Finds patterns in 3D data — like spotting objects in a video!' },
  BatchNorm2d:         { name:'⚖️ The Equalizer',        desc:'Keeps all the numbers balanced so no layer gets too loud or too quiet.' },
  BatchNorm1d:         { name:'⚖️ Balance Keeper',       desc:'Makes sure everything stays in a nice range so learning goes smoothly.' },
  LayerNorm:           { name:'📏 Fair Measurer',        desc:'Makes sure every value gets measured on the same scale.' },
  GroupNorm:           { name:'👥 Group Balancer',       desc:'Balances values in small groups — like making sure all teams are equal!' },
  ReLU:                { name:'🚦 Green-Light Filter',   desc:'Only lets positive signals through — like a traffic light showing only green!' },
  LeakyReLU:           { name:'🚦 Almost-Green Filter',  desc:'Lets almost everything through — even a tiny bit of negative stuff.' },
  SiLU:                { name:'🌊 Smooth Filter',        desc:'A smooth, smart version of the traffic light — used in YOLO!' },
  GELU:                { name:'✨ Smart Gate',            desc:'A clever gate that decides softly which signals matter — used in GPT!' },
  ELU:                 { name:'🎚️ Soft Gate',            desc:'Lets some negative signals through smoothly — like a dimmer switch.' },
  Sigmoid:             { name:'⚡ Yes/No Decider',        desc:'Turns any number into 0-to-1 — perfect for asking yes or no questions!' },
  Tanh:                { name:'↔️ Plus/Minus Decider',   desc:'Goes from -1 to 1 — can say "definitely yes" or "definitely no".' },
  Softmax:             { name:'🥧 Pie-Chart Maker',       desc:'Turns numbers into percentages that always add up to 100% — like slicing a pie!' },
  Linear:              { name:'🧠 Decision Maker',        desc:'Combines all the clues collected and makes the final decision!' },
  MaxPool2d:           { name:'🏆 Champion Picker',       desc:'Looks at a group of numbers and keeps only the biggest — picks the class champion!' },
  AvgPool2d:           { name:'📊 The Averager',          desc:'Takes the average of a group — like calculating the class grade average.' },
  AdaptiveAvgPool2d:   { name:'📐 Smart Sizer',           desc:'Resizes information to a fixed size automatically — very handy!' },
  Dropout:             { name:'🎲 Random Off-Switch',     desc:'Randomly turns off neurons during training so the AI stays sharp and doesn\'t cheat!' },
  Dropout2d:           { name:'🎲 Channel Off-Switch',    desc:'Turns off whole channels at random — keeps the model from being lazy.' },
  Upsample:            { name:'🔭 Zoom In',               desc:'Makes a small image bigger — like zooming into a photo on your phone.' },
  ConvTranspose2d:     { name:'🔄 Reverse Detective',     desc:'Works backwards — expands small features into a bigger image.' },
  MultiheadAttention:  { name:'👀 Super Looker',          desc:'Looks at everything from multiple angles at once — the secret of ChatGPT!' },
  Embedding:           { name:'📖 Word Translator',       desc:'Turns words into numbers the AI understands — like a secret code book.' },
  LSTM:                { name:'🐘 Long Memory',           desc:'Remembers things from a long time ago in a sequence — like an elephant!' },
  GRU:                 { name:'🧠 Quick Memory',          desc:'A simpler but fast memory cell — like writing notes on a sticky note.' },
};

function getAnalogy(layerType) {
  return LAYER_ANALOGIES[layerType] || { name:`⚙️ ${layerType}`, desc:'A special processing step that transforms the data in a useful way.' };
}

// ── Fun facts ─────────────────────────────────────────────────────
const LAYER_FACTS = {
  Conv2d:             { year:1989, model:'LeNet-5 by Yann LeCun', fact:'Inspired by the human visual cortex! Your brain does this too.' },
  BatchNorm2d:        { year:2015, model:'Google Brain',           fact:'Made training 14× faster when it was invented!' },
  ReLU:               { year:2010, model:'AlexNet (2012)',         fact:'Replaced Sigmoid and sped up training 6× — simple is powerful!' },
  Linear:             { year:1958, model:'The Perceptron',         fact:'The first ever neural network layer — invented over 60 years ago!' },
  MaxPool2d:          { year:1989, model:'LeNet',                  fact:'Shrinks the image while keeping all the important features.' },
  Dropout:            { year:2012, model:'AlexNet',                fact:'Invented to stop AI from memorising the answers instead of learning!' },
  MultiheadAttention: { year:2017, model:'Transformer (Google)',   fact:'"Attention is All You Need" — the paper that started the AI revolution!' },
  LSTM:               { year:1997, model:'Hochreiter & Schmidhuber', fact:'Can remember sequences over 1000 steps long — incredible!' },
  SiLU:               { year:2017, model:'EfficientNet / YOLOv5+', fact:'Discovered by Google Brain using automated neural architecture search!' },
  Softmax:            { year:1959, model:'Boltzmann Machines',     fact:'Turns raw scores into probabilities — used in almost every classifier!' },
};

function getLayerFact(layerType) { return LAYER_FACTS[layerType] || null; }

// ── Health emoji ──────────────────────────────────────────────────
function getHealthEmoji(energy) {
  if (energy > 0.75) return { emoji:'🔥', label:'Very Active!',   color:'#ef4444' };
  if (energy > 0.5)  return { emoji:'💪', label:'Active',         color:'#f97316' };
  if (energy > 0.2)  return { emoji:'😊', label:'Normal',         color:'#22c55e' };
  if (energy > 0.05) return { emoji:'😴', label:'Quiet',          color:'#6b7280' };
  return               { emoji:'⚠️', label:'Barely Active',  color:'#eab308' };
}

// ── Complexity stars ──────────────────────────────────────────────
function getComplexityStars(totalParams) {
  return Math.min(5, Math.max(1, Math.ceil(Math.log10(totalParams + 1) / 1.5)));
}

function renderStars(n) {
  return Array.from({length:5}, (_,i) =>
    `<span class="star ${i < n ? 'filled' : 'empty'}">★</span>`
  ).join('');
}

// ── Silly metric ──────────────────────────────────────────────────
const BRAIN_SIZES = [
  { name:'🐝 bee brain',    neurons:9.5e5  },
  { name:'🐜 ant brain',    neurons:2.5e5  },
  { name:'🐟 goldfish',     neurons:3e7    },
  { name:'🐦 pigeon',       neurons:3.1e8  },
  { name:'🐱 cat',          neurons:7.6e8  },
  { name:'🐕 dog',          neurons:5.3e8  },
  { name:'🐬 dolphin',      neurons:3.7e10 },
  { name:'🧠 human brain',  neurons:8.6e10 },
];

function getSillyMetric(totalParams) {
  const closest = BRAIN_SIZES.reduce((prev, cur) =>
    Math.abs(cur.neurons - totalParams) < Math.abs(prev.neurons - totalParams) ? cur : prev
  );
  const ratio = (totalParams / closest.neurons).toFixed(1);
  if (ratio >= 1) return `This model has the same number of connections as <strong>${ratio}× a ${closest.name}</strong>! 🤯`;
  return `This model has <strong>${(1/ratio).toFixed(1)}× fewer</strong> connections than a ${closest.name} 🐣`;
}

// ── Glossary ──────────────────────────────────────────────────────
const GLOSSARY = {
  'Neuron':       'The basic unit of a neural network — like a single brain cell. It receives signals, does some math, and passes a result on.',
  'Layer':        'A group of neurons that all work at the same step. Information flows layer by layer from input to output.',
  'Weight':       'A number that controls how strongly one neuron affects the next. The AI learns by adjusting these numbers.',
  'Bias':         'An extra number added to a neuron\'s output — helps the model shift its decision boundary.',
  'Activation':   'A function that decides whether a neuron "fires" or not. Like a switch that controls the signal.',
  'Training':     'Teaching the model by showing it thousands of examples and adjusting weights to reduce mistakes.',
  'Inference':    'Using the trained model to make predictions on new data — no learning happening!',
  'FLOPs':        'Floating Point Operations — a measure of how much math the model does. More FLOPs = heavier computation.',
  'Parameters':   'All the weights and biases in the model. More parameters = more capacity to learn complex things.',
  'Gradient':     'Tells the model which direction to adjust each weight to reduce its mistakes.',
  'Backprop':     'Backpropagation — the algorithm that sends gradients backwards through the network to update weights.',
  'Overfitting':  'When the model memorises the training data instead of learning general patterns.',
  'Dropout':      'Randomly ignoring some neurons during training to prevent overfitting.',
  'Pooling':      'Shrinking a feature map by summarising a small region (max or average) into one value.',
  'Feature Map':  'The output of a conv layer — like a "scan" of the image for a specific pattern.',
  'Kernel':       'The small filter used in a conv layer — slides across the image looking for patterns.',
  'Stride':       'How many pixels the kernel moves at each step. Larger stride = smaller output.',
  'Padding':      'Adding zeros around the edge of an image so the kernel can cover edge pixels.',
  'Softmax':      'Converts raw scores into probabilities. The class with the highest probability is the prediction.',
  'Attention':    'A mechanism that lets the model focus on the most relevant parts of the input.',
  'Embedding':    'A way to represent words or categories as dense number vectors.',
  'Batch':        'A group of training samples processed together. Bigger batches = more stable gradients.',
  'Epoch':        'One full pass through the entire training dataset.',
  'Loss':         'A score that measures how wrong the model\'s predictions are. Lower is better!',
  'Optimizer':    'The algorithm that adjusts weights based on gradients. Common ones: Adam, SGD.',
  'GradCAM':      'Gradient-weighted Class Activation Mapping — shows which part of the image the model used to make its decision.',
  'Saliency Map': 'A heatmap showing which pixels of the input image are most important for the prediction.',
  'Skip Connection': 'A shortcut that passes data from an earlier layer directly to a later one, skipping some layers.',
  'Normalization':'Scaling numbers to a standard range so training is more stable.',
  'Receptive Field': 'The region of the input image that a particular neuron can "see".',
};

function toggleGlossary() {
  let panel = document.getElementById('glossary-panel');
  if (!panel) {
    panel = _buildGlossaryPanel();
    document.body.appendChild(panel);
    setTimeout(() => panel.classList.add('open'), 10);
  } else {
    panel.classList.toggle('open');
  }
}

function _buildGlossaryPanel() {
  const panel = document.createElement('div');
  panel.id = 'glossary-panel';
  panel.innerHTML = `
    <div class="glossary-header">
      <span>📖 ML Glossary</span>
      <button onclick="toggleGlossary()">✕</button>
    </div>
    <div class="glossary-body">
      ${Object.entries(GLOSSARY).sort(([a],[b])=>a.localeCompare(b)).map(([term,def])=>`
        <div class="glossary-entry">
          <div class="glossary-term">${term}</div>
          <div class="glossary-def">${def}</div>
        </div>`).join('')}
    </div>`;
  return panel;
}

// ── Journey progress ──────────────────────────────────────────────
window._exploredLayers = new Set(JSON.parse(localStorage.getItem('mi-explored') || '[]'));

function markLayerExplored(layerId) {
  window._exploredLayers.add(layerId);
  localStorage.setItem('mi-explored', JSON.stringify([...window._exploredLayers]));
  updateJourneyBar();
  checkAchievements();
}

function getExploredPct() {
  if (!modelData?.nodes?.length) return 0;
  return Math.round(window._exploredLayers.size / modelData.nodes.length * 100);
}

function updateJourneyBar() {
  const bar = document.getElementById('journey-fill');
  if (bar) bar.style.width = getExploredPct() + '%';
  const label = document.getElementById('journey-label');
  if (label) label.textContent = `${getExploredPct()}% explored`;
}

// ── Achievements ──────────────────────────────────────────────────
const ACHIEVEMENTS = [
  { id:'first-layer',   label:'🌟 First Steps',      desc:'You clicked your first layer!',             check: c => c.explored >= 1 },
  { id:'conv-master',   label:'🔍 Pattern Master',    desc:'You explored 5 Conv layers!',               check: c => c.convCount >= 5 },
  { id:'half-explorer', label:'🗺️ Half Explorer',     desc:'You explored 50% of the model!',            check: c => c.pct >= 50 },
  { id:'full-explorer', label:'🏆 Full Explorer!',    desc:'You explored ALL layers! Incredible!',      check: c => c.pct >= 100 },
  { id:'ran-inference', label:'🖼️ Image Wizard',      desc:'You ran your first image through the model!', check: c => c.hasInference },
  { id:'lit-path',      label:'⚡ Path Lighter',      desc:'You lit up the decision path!',             check: c => c.hasAttribution },
  { id:'theme-changer', label:'🎨 Style Master',      desc:'You changed the theme!',                    check: c => c.changedTheme },
];

window._earnedAchievements = new Set(JSON.parse(localStorage.getItem('mi-achievements') || '[]'));

function checkAchievements() {
  if (!modelData) return;
  const convCount = [...window._exploredLayers].filter(id => {
    const n = modelData.nodes.find(n => n.id === id);
    return n?.category === 'conv';
  }).length;

  const ctx = {
    explored:      window._exploredLayers.size,
    convCount,
    pct:           getExploredPct(),
    hasInference:  !!featureMaps,
    hasAttribution:!!attribution,
    changedTheme:  localStorage.getItem('mi-theme') !== 'dark' && !!localStorage.getItem('mi-theme'),
  };

  ACHIEVEMENTS.forEach(a => {
    if (!window._earnedAchievements.has(a.id) && a.check(ctx)) {
      window._earnedAchievements.add(a.id);
      localStorage.setItem('mi-achievements', JSON.stringify([...window._earnedAchievements]));
      _showAchievementToast(a);
      fireCelebration();
    }
  });
}

function _showAchievementToast(achievement) {
  const el = document.createElement('div');
  el.className = 'achievement-toast';
  el.innerHTML = `<strong>${achievement.label}</strong><br><span>${achievement.desc}</span>`;
  document.body.appendChild(el);
  setTimeout(() => el.classList.add('show'), 10);
  setTimeout(() => { el.classList.remove('show'); setTimeout(() => el.remove(), 400); }, 4000);
}

// ── Story mode ────────────────────────────────────────────────────
window._storyModeActive = false;
window._originalLabels  = {};

function toggleStoryMode() {
  window._storyModeActive = !window._storyModeActive;
  document.body.classList.toggle('story-mode', window._storyModeActive);

  const btn = document.getElementById('btn-story-mode');
  if (btn) btn.classList.toggle('active', window._storyModeActive);

  if (!cy || !modelData) return;

  if (window._storyModeActive) {
    // Replace Cytoscape node labels with fun names
    cy.nodes().forEach(node => {
      const nd = modelData.nodes.find(n => n.id === node.id());
      if (!nd) return;
      window._originalLabels[node.id()] = node.data('label');
      const analogy = getAnalogy(nd.layer_type);
      node.data('label', analogy.name.split(' ').slice(1).join(' ')); // drop emoji for node
    });
    // Replace sidebar names
    document.querySelectorAll('.layer-item').forEach(el => {
      const nd = modelData.nodes.find(n => n.id === el.dataset.id);
      if (!nd) return;
      const span = el.querySelector('.layer-item-type');
      if (span) {
        window._originalLabels['sidebar_' + el.dataset.id] = span.textContent;
        span.textContent = getAnalogy(nd.layer_type).name;
      }
    });
    showToast('📖 Story Mode ON — layers now speak plain English!');
  } else {
    // Restore
    cy.nodes().forEach(node => {
      if (window._originalLabels[node.id()]) node.data('label', window._originalLabels[node.id()]);
    });
    document.querySelectorAll('.layer-item').forEach(el => {
      const key = 'sidebar_' + el.dataset.id;
      if (window._originalLabels[key]) {
        const span = el.querySelector('.layer-item-type');
        if (span) span.textContent = window._originalLabels[key];
      }
    });
    showToast('Story Mode OFF');
  }
}

// ── Confetti ──────────────────────────────────────────────────────
function fireCelebration() {
  if (typeof confetti === 'function') {
    confetti({ particleCount: 120, spread: 80, origin: { y: 0.5 } });
    return;
  }
  // CSS fallback — just a brief toast flash
  document.body.style.animation = 'none';
}

// ── Tour walkthrough ──────────────────────────────────────────────
const TOUR_STEPS = [
  { target:'#arch-view',    title:'👋 Welcome to Model Inspector!',   body:'This is the Architecture View — every box is a layer in the model. Scroll to zoom, drag to pan.',                  arrow:'bottom' },
  { target:'#sidebar',      title:'📋 Layer List',                    body:'All layers are listed here. Click any layer to zoom to it and see details. Use the search box to filter!',         arrow:'right' },
  { target:'#details-panel',title:'🔍 Layer Details',                 body:'When you click a layer, all its details appear here — shapes, parameters, activation functions and more.',          arrow:'left'  },
  { target:'#bottom-bar',   title:'🖼️ Image Inference',               body:'Drop any image here! The model will process it and you\'ll see which neurons fired at every layer.',               arrow:'top'   },
  { target:'#view-toggle',  title:'🧠 Two Views',                     body:'Switch to Neuron View to see individual neurons as circles — after inference they light up to show the active path!', arrow:'bottom'},
  { target:'#theme-picker', title:'🎨 Pick a Theme',                  body:'Change the colour scheme to match your mood — try Ocean or Catppuccin for a relaxing experience!',                 arrow:'bottom'},
  { target:'#btn-kids-mode',title:'🎉 Kids Mode',                     body:'Turn on Kids Mode to see plain-English names for every layer, fun facts, health emojis, and achievements!',        arrow:'bottom'},
];

let _tourStep = 0;

function startTour() {
  _tourStep = 0;
  document.body.classList.add('tour-active');
  _showTourStep();
}

function _showTourStep() {
  let overlay = document.getElementById('tour-overlay');
  if (!overlay) {
    overlay = document.createElement('div');
    overlay.id = 'tour-overlay';
    document.body.appendChild(overlay);
  }
  overlay.innerHTML = '';

  const step  = TOUR_STEPS[_tourStep];
  const target = document.querySelector(step.target);
  const rect   = target?.getBoundingClientRect();

  if (target && rect) {
    const hl = document.createElement('div');
    hl.className = 'tour-highlight';
    hl.style.cssText = `position:fixed;top:${rect.top-4}px;left:${rect.left-4}px;width:${rect.width+8}px;height:${rect.height+8}px;border-radius:8px;pointer-events:none;z-index:1001`;
    overlay.appendChild(hl);
  }

  const card = document.createElement('div');
  card.className = `tour-step arrow-${step.arrow}`;
  card.innerHTML = `
    <div class="tour-step-title">${step.title}</div>
    <div class="tour-step-body">${step.body}</div>
    <div class="tour-nav">
      <span class="tour-counter">${_tourStep+1} / ${TOUR_STEPS.length}</span>
      <div style="display:flex;gap:8px">
        ${_tourStep > 0 ? '<button class="tour-btn" onclick="prevTourStep()">← Back</button>' : ''}
        ${_tourStep < TOUR_STEPS.length-1
          ? '<button class="tour-btn primary" onclick="nextTourStep()">Next →</button>'
          : '<button class="tour-btn primary" onclick="endTour()">🎉 Let\'s go!</button>'}
        <button class="tour-btn" onclick="endTour()" style="opacity:.6">Skip</button>
      </div>
    </div>`;

  // Position card near target
  if (rect) {
    const top  = step.arrow === 'top'    ? rect.bottom + 12 : rect.top - 150;
    const left = Math.min(Math.max(rect.left, 10), window.innerWidth - 330);
    card.style.cssText = `position:fixed;top:${Math.max(10,top)}px;left:${left}px;z-index:1002`;
  } else {
    card.style.cssText = 'position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);z-index:1002';
  }

  overlay.appendChild(card);
}

function nextTourStep() { if (_tourStep < TOUR_STEPS.length-1) { _tourStep++; _showTourStep(); } }
function prevTourStep() { if (_tourStep > 0) { _tourStep--; _showTourStep(); } }
function endTour() {
  document.getElementById('tour-overlay')?.remove();
  document.body.classList.remove('tour-active');
  localStorage.setItem('mi-tour-done', '1');
}

// ── Kids mode master toggle ───────────────────────────────────────
window._kidsModeActive = false;

function toggleKidsMode() {
  window._kidsModeActive = !window._kidsModeActive;
  document.body.classList.toggle('kids-mode', window._kidsModeActive);
  localStorage.setItem('mi-kids', window._kidsModeActive ? '1' : '0');

  const btn = document.getElementById('btn-kids-mode');
  if (btn) btn.classList.toggle('active', window._kidsModeActive);

  const mascot = document.getElementById('mascot');
  if (mascot) mascot.style.display = window._kidsModeActive ? 'flex' : 'none';

  const journeyBar = document.getElementById('journey-bar');
  if (journeyBar) journeyBar.style.display = window._kidsModeActive ? 'flex' : 'none';

  if (window._kidsModeActive) {
    document.getElementById('app-title').textContent = 'Model Explorer 🤖';
    _addHealthEmojisToSidebar();
    showToast('🧩 Easy Mode ON! Explore the model!');
    if (!localStorage.getItem('mi-tour-done')) setTimeout(startTour, 600);
  } else {
    document.getElementById('app-title').textContent = 'Model Inspector';
    document.querySelectorAll('.health-badge').forEach(b => b.remove());
    showToast('Easy Mode OFF');
  }
}

function _addHealthEmojisToSidebar() {
  document.querySelectorAll('.layer-item').forEach(el => {
    if (el.querySelector('.health-badge')) return;
    const nd = modelData?.nodes.find(n => n.id === el.dataset.id);
    if (!nd) return;
    const fm = featureMaps?.[nd.id];
    const energy = fm ? Math.min(Math.abs(fm.stats?.mean || 0) * 5, 1) : 0;
    const { emoji } = getHealthEmoji(energy);
    const badge = document.createElement('span');
    badge.className = 'health-badge';
    badge.textContent = emoji;
    el.appendChild(badge);
  });
}

function initKidsFeatures() {
  // Restore kids mode from localStorage
  if (localStorage.getItem('mi-kids') === '1') {
    setTimeout(() => { window._kidsModeActive = false; toggleKidsMode(); }, 500);
  }
  // Build journey bar
  const bar = document.getElementById('journey-bar');
  if (bar) {
    bar.innerHTML = `<div id="journey-fill" style="height:100%;background:linear-gradient(90deg,var(--accent),#a78bfa);border-radius:2px;transition:width .4s ease;width:0%"></div>
      <span id="journey-label" style="position:absolute;right:8px;top:50%;transform:translateY(-50%);font-size:10px;color:var(--text-muted)">0% explored</span>`;
    updateJourneyBar();
  }
}
