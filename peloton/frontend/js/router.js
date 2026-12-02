/* Peloton Clean-Loop Hash Router (Overview removed — lands directly on Editions & Stages front page) */
import { api } from '/static/js/api.js';
import { CommandPaletteShell, esc } from '/static/js/components/ui.js';
import { renderEditions } from '/static/js/pages/editions.js';

const ROUTES = {
  editions: async (r, q) => renderEditions(r, q),
  riders: async (r, q) => (await import('/static/js/pages/riders.js')).renderRiders(r, q),
  compare: async (r, q) => (await import('/static/js/pages/compare.js')).renderCompare(r, q),
  lab: async (r, q) => (await import('/static/js/pages/lab.js')).renderLab(r, q),
  'data-studio': async (r, q) => (await import('/static/js/pages/data_studio.js')).renderDataStudio(r, q),
};

async function renderRoute() {
  const raw = (location.hash || '#/editions').replace(/^#\/?/, '');
  const [rt, qs] = raw.split('?');
  const route = ROUTES[rt] ? rt : 'editions';
  document.querySelectorAll('.nav-link').forEach((a) => a.classList.toggle('active', a.dataset.route === route));
  const root = document.getElementById('app-root');
  if (!root) return;
  try { await ROUTES[route](root, new URLSearchParams(qs || '')); } catch (err) {
    root.innerHTML = `<div class="card"><h2>Error loading view</h2><p class="caption">${esc(err.message)}</p></div>`;
  }
}

window.addEventListener('hashchange', renderRoute);
window.addEventListener('DOMContentLoaded', () => {
  const saved = localStorage.getItem('peloton-theme') || 'dark';
  document.documentElement.dataset.theme = saved;
  const tbtn = document.getElementById('theme-toggle');
  const sync = () => { if (tbtn) tbtn.textContent = document.documentElement.dataset.theme === 'dark' ? 'Light' : 'Dark'; };
  sync();
  tbtn?.addEventListener('click', () => {
    document.documentElement.dataset.theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    localStorage.setItem('peloton-theme', document.documentElement.dataset.theme);
    sync(); renderRoute();
  });

  const host = document.getElementById('cmd-host');
  host.innerHTML = CommandPaletteShell();
  const bd = document.getElementById('cmd-backdrop'), inp = document.getElementById('cmd-input'), resBox = document.getElementById('cmd-results');
  const open = () => { bd.classList.add('open'); inp.value = ''; inp.focus(); };
  const close = () => bd.classList.remove('open');
  document.getElementById('cmd-trigger')?.addEventListener('click', open);
  bd.addEventListener('click', (e) => { if (e.target === bd) close(); });
  document.addEventListener('keydown', (e) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); open(); } if (e.key === 'Escape') close(); });
  inp.addEventListener('input', async () => {
    if (inp.value.trim().length < 2) return;
    const r = await api.search(inp.value.trim());
    const items = [
      ...(r.riders || []).map((x) => `<a class="cmd-item" href="#/riders?id=${encodeURIComponent(x.rider_id)}"><strong>${esc(x.name)}</strong><span class="caption mono">${x.gc_wins_official} GC · ${x.stage_wins} stages</span></a>`),
      ...(r.editions || []).map((e) => `<a class="cmd-item" href="#/editions?year=${e.year}"><strong>Edition ${e.year}</strong><span class="caption">${esc(e.winner_official_name)}</span></a>`),
    ];
    resBox.innerHTML = items.join('') || '<div class="caption" style="padding:12px;">No matches.</div>';
    resBox.querySelectorAll('.cmd-item').forEach((a) => a.addEventListener('click', close));
  });

  renderRoute();
});
