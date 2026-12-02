/* Peloton 20-Component Editorial UI Library */
import { PALETTE, exportRowsToCsv, exportSvgToPng } from '/static/vendor/peloton-charts.js';

export function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (m) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
}

export function DataBadge(type = 'simulated', label = null) {
  const m = {
    real: ['badge-real', label || 'Real data'],
    simulated: ['badge-sim', label || 'Simulated data'],
    derived: ['badge-derived', label || 'Estimated, derived'],
    amended: ['badge-amended', label || 'Result amended'],
    model: ['badge-model', label || 'Model estimate'],
  };
  const [cls, txt] = m[type] || m.simulated;
  return `<span class="badge ${cls}">${esc(txt)}</span>`;
}

export function JerseyDot(jersey, count = null) {
  const cfg = {
    yellow: { label: 'GC Yellow', style: 'background:var(--jersey-yellow);' },
    green: { label: 'Points Green', style: 'background:var(--jersey-green);' },
    polka: { label: 'Mountains Polka', cls: 'j-polka' },
    white: { label: 'Young White', style: 'background:var(--jersey-white);border:1px solid var(--border-strong);' },
  }[jersey] || { label: jersey, style: 'background:var(--accent);' };
  return `<span class="jersey-dot"><span class="j-circle ${cfg.cls || ''}" style="${cfg.style || ''}"></span><span>${esc(cfg.label)}${count !== null ? ` <strong class="mono">${count}d</strong>` : ''}</span></span>`;
}

export function RiderChip(name, idx = 0, removeId = null) {
  return `<span class="rider-chip"><span class="j-circle" style="background:${PALETTE[idx % PALETTE.length]};"></span><span>${esc(name)}</span>${removeId ? `<button class="btn btn-sm" style="padding:0 4px;border:none;background:transparent;" data-remove-rider="${esc(removeId)}">&times;</button>` : ''}</span>`;
}

export function StatCard({ label, value, sub = '', countTarget = null, badge = '' }) {
  return `<div class="card stat-card"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px;"><span class="stat-label">${esc(label)}</span>${badge}</div><div class="stat-value mono" ${countTarget !== null ? `data-count-to="${countTarget}"` : ''}>${value}</div>${sub ? `<div class="stat-sub">${esc(sub)}</div>` : ''}</div>`;
}

export function animateCountUps(root = document) {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  root.querySelectorAll('[data-count-to]').forEach((el) => {
    const tgt = Number(el.dataset.countTo);
    if (!Number.isFinite(tgt)) return;
    const t0 = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - t0) / 500);
      el.textContent = Math.round(tgt * (1 - Math.pow(1 - p, 3))).toLocaleString();
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

export function InsightCallout(text, label = 'Key Insight') {
  return `<div class="insight-callout"><span class="caption" style="text-transform:uppercase;letter-spacing:0.05em;display:block;margin-bottom:2px;">${esc(label)}</span>${esc(text)}</div>`;
}

export function MetricTooltip(formula) {
  return `<button class="btn btn-sm" type="button" title="${esc(formula)}" aria-label="${esc(formula)}" style="border-radius:999px;width:22px;height:22px;justify-content:center;padding:0;font-family:var(--font-mono);font-size:11px;">i</button>`;
}

export function SegmentedControl(id, options, activeVal) {
  return `<div class="segmented" role="tablist" data-seg-id="${esc(id)}">${options.map((o) => `<button type="button" role="tab" aria-selected="${o.value === activeVal}" class="seg-btn ${o.value === activeVal ? 'active' : ''}" data-seg-val="${esc(o.value)}">${esc(o.label)}</button>`).join('')}</div>`;
}

export function ChartCard({ id, title, subtitle = '', why = '', formula = '', badge = '', viewOptions = [], activeView = '', insight = '' }) {
  const sw = viewOptions.length > 1 ? SegmentedControl(`${id}-view`, viewOptions, activeView || viewOptions[0].value) : '';
  return `<section class="card chart-card" id="card-${esc(id)}">
    <div class="chart-header">
      <div class="chart-title-wrap">
        <div class="chart-title-row"><h3 class="chart-title">${esc(title)}</h3>${formula ? MetricTooltip(formula) : ''}${why ? `<span class="caption" title="${esc(why)}" style="cursor:help;border-bottom:1px dotted var(--text-3);">Why this chart</span>` : ''}${badge}</div>
        ${subtitle ? `<div class="chart-subtitle">${esc(subtitle)}</div>` : ''}
      </div>
      <div class="chart-controls">${sw}<button type="button" class="btn btn-sm" data-export-png="${esc(id)}">PNG</button><button type="button" class="btn btn-sm" data-export-csv="${esc(id)}">CSV</button></div>
    </div>
    <div class="chart-canvas" id="canvas-${esc(id)}"></div>
    <div class="chart-insight" id="insight-${esc(id)}">${esc(insight)}</div>
  </section>`;
}

export function wireChartCard(id, { onViewChange = null, getCsvRows = null } = {}) {
  const card = document.getElementById(`card-${id}`);
  if (!card) return;
  const canvas = document.getElementById(`canvas-${id}`);
  card.querySelector(`[data-export-png="${id}"]`)?.addEventListener('click', () => exportSvgToPng(canvas, `peloton-${id}.png`));
  card.querySelector(`[data-export-csv="${id}"]`)?.addEventListener('click', () => { const r = getCsvRows ? getCsvRows() : []; if (r.length) exportRowsToCsv(r, `peloton-${id}.csv`); });
  if (onViewChange) {
    card.querySelectorAll(`[data-seg-id="${id}-view"] .seg-btn`).forEach((b) => b.addEventListener('click', () => {
      card.querySelectorAll(`[data-seg-id="${id}-view"] .seg-btn`).forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      onViewChange(b.dataset.segVal);
    }));
  }
}

export function SkeletonChart(h = 260) { return `<div class="card"><div class="skeleton" style="height:18px;width:40%;margin-bottom:12px;"></div><div class="skeleton" style="height:${h}px;width:100%;"></div></div>`; }
export function EmptyState(title, msg) { return `<div class="empty-state"><h3 style="color:var(--text);">${esc(title)}</h3><p class="caption">${esc(msg)}</p></div>`; }
export function FilterBar(html, refineId = '') { return `<div class="filter-bar">${html}${refineId ? `<button type="button" class="btn btn-sm" id="btn-${esc(refineId)}">Refine</button>` : ''}</div>`; }
export function RefineDrawer(id, html) { return `<div class="refine-drawer" id="drawer-${esc(id)}">${html}</div>`; }
export function wireRefineDrawer(id) { document.getElementById(`btn-${id}`)?.addEventListener('click', () => document.getElementById(`drawer-${id}`)?.classList.toggle('open')); }
export function CompareTray(riders, extraHtml = '') { return `<div class="compare-tray"><span class="caption" style="text-transform:uppercase;">Compare (2–4)</span>${riders.map((r, i) => RiderChip(r.name, i, r.rider_id)).join('')}<div style="margin-left:auto;display:flex;gap:8px;">${extraHtml}</div></div>`; }
export function UploadDropzone(id = 'pel-dz') { return `<div class="dropzone" id="${esc(id)}" tabindex="0" role="button"><div style="font-weight:600;margin-bottom:4px;">Drop CSV, JSON, Excel, Parquet, or GPX route file</div><div class="caption">Chunked resumable upload · Supports 10k to 10M+ timing/GPS rows</div><input type="file" id="${esc(id)}-input" accept=".csv,.tsv,.json,.jsonl,.xlsx,.parquet,.gpx" style="display:none;" /></div>`; }
export function JobProgress({ label, pct, status, jobId = '' }) { return `<div class="card card-elevated" style="padding:12px 14px;"><div style="display:flex;justify-content:space-between;margin-bottom:6px;"><strong style="font-size:13px;">${esc(label)}</strong><span class="mono caption">${esc(status)} · ${pct}%</span></div><div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div></div>`; }
export function CommandPaletteShell() { return `<div class="modal-backdrop" id="cmd-backdrop" role="dialog" aria-modal="true"><div class="cmd-palette"><input type="text" class="cmd-input" id="cmd-input" placeholder="Search riders or editions (e.g. 2025, 1969)... (Esc to close)" /><div class="cmd-results" id="cmd-results"><div class="caption" style="padding:12px;">Type at least 2 characters...</div></div></div></div>`; }

export function renderVirtualTable(container, { columns, rows, maxHeight = 420, onRowClick = null }) {
  if (!rows.length) { container.innerHTML = EmptyState('No matching rows', 'Adjust filters or search.'); return; }
  container.innerHTML = `<div class="table-wrap" style="max-height:${maxHeight}px;overflow-y:auto;"><table class="data-table"><thead><tr>${columns.map((c) => `<th>${esc(c.label)}</th>`).join('')}</tr></thead><tbody>${rows.slice(0, 120).map((r, i) => `<tr data-idx="${i}" ${onRowClick ? 'style="cursor:pointer;"' : ''}>${columns.map((c) => `<td class="${c.num ? 'num' : ''}">${c.render ? c.render(r) : esc(r[c.key])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  if (onRowClick) container.querySelectorAll('tr[data-idx]').forEach((tr) => tr.addEventListener('click', () => onRowClick(rows[Number(tr.dataset.idx)])));
}
