'use strict';

const THEMES = [
  { id: 'dark',       label: 'Dark',        dot: '#131824', accent: '#4f8ef7' },
  { id: 'light',      label: 'Light',       dot: '#f0f2f7', accent: '#2563eb' },
  { id: 'ocean',      label: 'Ocean',       dot: '#0d2530', accent: '#22d3ee' },
  { id: 'forest',     label: 'Forest',      dot: '#0c1e10', accent: '#4ade80' },
  { id: 'catppuccin', label: 'Catppuccin',  dot: '#1e1e2e', accent: '#cba6f7' },
  { id: 'solarized',  label: 'Solarized',   dot: '#eee8d5', accent: '#b58900' },
  { id: 'midnight',   label: 'Midnight',    dot: '#10091e', accent: '#818cf8' },
  { id: 'rose',       label: 'Rose',        dot: '#261018', accent: '#fb7185' },
];

let _currentTheme = 'dark';

function initThemes() {
  const saved = localStorage.getItem('mi-theme') || 'dark';
  _buildThemePicker();
  applyTheme(saved, false);
}

function _buildThemePicker() {
  const picker = document.createElement('div');
  picker.id = 'theme-picker';
  picker.title = 'Choose theme';

  THEMES.forEach(t => {
    const dot = document.createElement('button');
    dot.className = 'theme-dot';
    dot.dataset.theme = t.id;
    dot.title = t.label;
    dot.style.background = t.dot;
    dot.style.setProperty('--dot-accent', t.accent);
    dot.onclick = () => applyTheme(t.id);
    picker.appendChild(dot);
  });

  // Insert before the view-toggle in header-right
  const hr = document.getElementById('header-right');
  const vt = document.getElementById('view-toggle');
  hr.insertBefore(picker, vt);
}

function applyTheme(themeId, save = true) {
  // Strip old theme classes
  document.body.classList.forEach(cls => {
    if (cls.startsWith('theme-')) document.body.classList.remove(cls);
  });
  document.body.classList.add('theme-' + themeId);
  _currentTheme = themeId;

  if (save) localStorage.setItem('mi-theme', themeId);

  // Update active dot ring
  document.querySelectorAll('.theme-dot').forEach(d => {
    d.classList.toggle('active', d.dataset.theme === themeId);
  });

  // Refresh neuron canvas background (it reads --bg-0 from CSS)
  if (window.neuronVC) {
    window.neuronVC._dirty = true;
    window.neuronVC._offBase = null;
    window.neuronVC._offData = null;
    window.neuronVC._sched(true);
  }

  // Refresh cytoscape edge colours to match new border colour
  if (window.cy) {
    const borderCol = getComputedStyle(document.body)
      .getPropertyValue('--border').trim() || '#2c3752';
    window.cy.style()
      .selector('edge')
      .style({ 'line-color': borderCol, 'target-arrow-color': borderCol })
      .update();
  }
}

function getCurrentThemeBg() {
  return getComputedStyle(document.body).getPropertyValue('--bg-0').trim() || '#0c0f18';
}
