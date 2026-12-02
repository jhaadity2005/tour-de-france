/* Peloton Offline-First Chart & Synced StageMap + ElevationProfile Engine */
export const PALETTE = ['#FFD100', '#00A859', '#E62E2D', '#4C8DFF', '#FFFFFF', '#6E768A'];
const NS = 'http://www.w3.org/2000/svg';

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = String(text);
  return n;
}

function tipEl() {
  let t = document.getElementById('pel-tip');
  if (!t) { t = document.createElement('div'); t.id = 'pel-tip'; t.className = 'chart-tooltip'; document.body.appendChild(t); }
  return t;
}

function bindTip(node, html) {
  node.style.cursor = 'pointer';
  node.addEventListener('mouseenter', (e) => { const t = tipEl(); t.innerHTML = html; t.style.display = 'block'; t.style.left = `${Math.min(window.innerWidth - 250, e.clientX + 12)}px`; t.style.top = `${Math.max(10, e.clientY - 28)}px`; });
  node.addEventListener('mousemove', (e) => { const t = tipEl(); t.style.left = `${Math.min(window.innerWidth - 250, e.clientX + 12)}px`; t.style.top = `${Math.max(10, e.clientY - 28)}px`; });
  node.addEventListener('mouseleave', () => { tipEl().style.display = 'none'; });
}

function makeSvg(container, w, h, aria = 'Chart') {
  container.innerHTML = '';
  const s = el('svg', { viewBox: `0 0 ${w} ${h}`, width: '100%', height: '100%', role: 'img', 'aria-label': aria, style: 'display:block;max-height:400px;overflow:visible;' });
  container.appendChild(s);
  return s;
}

/* Signature Visual: Synced Dark Desaturated StageMap + Gradient ElevationProfile */
export function renderSyncedMapAndProfile(mapBox, profBox, coords, climbs = [], stageMeta = {}) {
  if (!coords || coords.length < 2) return;
  const W = Math.max(460, profBox.clientWidth || 560), H = 260;
  const pad = { t: 24, r: 24, b: 34, l: 52 };

  // 1. Dark Desaturated Map
  const mW = Math.max(420, mapBox.clientWidth || 480), mH = 260;
  const mSvg = makeSvg(mapBox, mW, mH, 'Stage route map');
  mSvg.appendChild(el('rect', { x: 0, y: 0, width: mW, height: mH, rx: 12, fill: 'var(--bg)', stroke: 'var(--border)' }));
  // Subtle coordinate grid
  for (let i = 1; i < 6; i++) {
    mSvg.appendChild(el('line', { x1: (mW / 6) * i, x2: (mW / 6) * i, y1: 0, y2: mH, stroke: 'var(--c-grid)' }));
    mSvg.appendChild(el('line', { x1: 0, x2: mW, y1: (mH / 6) * i, y2: (mH / 6) * i, stroke: 'var(--c-grid)' }));
  }

  const lons = coords.map((c) => c[0]), lats = coords.map((c) => c[1]);
  const lonMin = Math.min(...lons), lonMax = Math.max(...lons) + 1e-4;
  const latMin = Math.min(...lats), latMax = Math.max(...lats) + 1e-4;
  const mx = (lon) => 36 + ((lon - lonMin) / (lonMax - lonMin)) * (mW - 72);
  const my = (lat) => mH - 34 - ((lat - latMin) / (latMax - latMin)) * (mH - 68);

  const routeD = coords.map((c, i) => `${i === 0 ? 'M' : 'L'}${mx(c[0]).toFixed(1)},${my(c[1]).toFixed(1)}`).join(' ');
  mSvg.appendChild(el('path', { d: routeD, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 3, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
  mSvg.appendChild(el('circle', { cx: mx(coords[0][0]), cy: my(coords[0][1]), r: 5, fill: '#2BB673' }));
  mSvg.appendChild(el('text', { x: mx(coords[0][0]) + 8, y: my(coords[0][1]) + 4, fill: 'var(--text-2)', 'font-size': 11 }, stageMeta.start_city || 'Start'));
  const lastC = coords[coords.length - 1];
  mSvg.appendChild(el('circle', { cx: mx(lastC[0]), cy: my(lastC[1]), r: 5, fill: '#E5484D' }));
  mSvg.appendChild(el('text', { x: mx(lastC[0]) - 8, y: my(lastC[1]) - 8, 'text-anchor': 'end', fill: 'var(--text-2)', 'font-size': 11 }, stageMeta.finish_city || 'Finish'));

  const mapMarker = el('circle', { cx: mx(coords[0][0]), cy: my(coords[0][1]), r: 6.5, fill: '#FFFFFF', stroke: 'var(--accent)', 'stroke-width': 3, opacity: 0 });
  mSvg.appendChild(mapMarker);

  // 2. Elevation Profile Area Chart
  const pSvg = makeSvg(profBox, W, H, 'Stage elevation profile');
  const dists = coords.map((c) => c[3]), elevs = coords.map((c) => c[2]);
  const dMax = Math.max(...dists, 1), eMin = 0, eMax = Math.max(...elevs, 500) * 1.15;
  const px = (d) => pad.l + (d / dMax) * (W - pad.l - pad.r);
  const py = (e) => H - pad.b - ((e - eMin) / (eMax - eMin)) * (H - pad.t - pad.b);

  for (let i = 0; i <= 4; i++) {
    const ev = (i / 4) * eMax;
    pSvg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: py(ev), y2: py(ev), stroke: 'var(--c-grid)' }));
    pSvg.appendChild(el('text', { x: pad.l - 8, y: py(ev) + 4, 'text-anchor': 'end', fill: 'var(--text-3)', 'font-size': 10, class: 'mono' }, `${Math.round(ev)}m`));
  }
  const lineD = coords.map((c, i) => `${i === 0 ? 'M' : 'L'}${px(c[3]).toFixed(1)},${py(c[2]).toFixed(1)}`).join(' ');
  const areaD = `${lineD} L${px(dMax).toFixed(1)},${py(0).toFixed(1)} L${px(0).toFixed(1)},${py(0).toFixed(1)} Z`;
  pSvg.appendChild(el('path', { d: areaD, fill: 'var(--accent)', 'fill-opacity': 0.22 }));
  pSvg.appendChild(el('path', { d: lineD, fill: 'none', stroke: 'var(--accent)', 'stroke-width': 2.4 }));

  // Climb category flags
  climbs.forEach((cl) => {
    const cx = px(Math.min(dMax, cl.km_mark || dMax * 0.7));
    pSvg.appendChild(el('line', { x1: cx, x2: cx, y1: pad.t + 6, y2: H - pad.b, stroke: '#E5484D', 'stroke-dasharray': '3 3' }));
    pSvg.appendChild(el('text', { x: cx, y: pad.t + 2, 'text-anchor': 'middle', fill: '#E5484D', 'font-size': 10, 'font-weight': 700, class: 'mono' }, `Cat ${cl.cat}`));
  });

  // Crosshair synced with Map marker
  const crossLine = el('line', { x1: pad.l, x2: pad.l, y1: pad.t, y2: H - pad.b, stroke: 'var(--text-2)', 'stroke-dasharray': '2 2', opacity: 0 });
  const profDot = el('circle', { cx: pad.l, cy: py(elevs[0]), r: 4.5, fill: 'var(--accent)', stroke: '#fff', 'stroke-width': 1.5, opacity: 0 });
  pSvg.appendChild(crossLine);
  pSvg.appendChild(profDot);

  const hit = el('rect', { x: pad.l, y: pad.t, width: W - pad.l - pad.r, height: H - pad.t - pad.b, fill: 'transparent', style: 'cursor:crosshair;' });
  hit.addEventListener('mousemove', (e) => {
    const rect = hit.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const idx = Math.min(coords.length - 1, Math.round(frac * (coords.length - 1)));
    const pt = coords[idx];
    crossLine.setAttribute('x1', px(pt[3])); crossLine.setAttribute('x2', px(pt[3])); crossLine.setAttribute('opacity', '1');
    profDot.setAttribute('cx', px(pt[3])); profDot.setAttribute('cy', py(pt[2])); profDot.setAttribute('opacity', '1');
    mapMarker.setAttribute('cx', mx(pt[0])); mapMarker.setAttribute('cy', my(pt[1])); mapMarker.setAttribute('opacity', '1');
    const t = tipEl();
    t.innerHTML = `<strong>${pt[3]} km</strong> · <span class="mono">${pt[2]} m elev</span>`;
    t.style.display = 'block';
    t.style.left = `${Math.min(window.innerWidth - 200, e.clientX + 12)}px`;
    t.style.top = `${Math.max(10, e.clientY - 28)}px`;
  });
  hit.addEventListener('mouseleave', () => {
    crossLine.setAttribute('opacity', '0'); profDot.setAttribute('opacity', '0'); mapMarker.setAttribute('opacity', '0');
    tipEl().style.display = 'none';
  });
  pSvg.appendChild(hit);
}

export function renderLineChart(container, cfg) {
  const W = Math.max(520, container.clientWidth || 660), H = cfg.height || 290;
  const pad = { t: 22, r: 92, b: 38, l: 54 };
  const svg = makeSvg(container, W, H, cfg.ariaLabel || 'Line chart');
  const series = (cfg.series || []).map((s, i) => ({ ...s, color: s.color || PALETTE[i % PALETTE.length] }));
  const allX = series.flatMap((s) => s.points.map((p) => Number(p.x)));
  const allY = series.flatMap((s) => s.points.map((p) => Number(p.y)));
  if (!allX.length) return;
  const xMin = cfg.xMin ?? Math.min(...allX), xMax = cfg.xMax ?? Math.max(...allX);
  let yMin = cfg.yMin ?? Math.min(...allY), yMax = cfg.yMax ?? Math.max(...allY);
  if (yMax - yMin < 1e-6) { yMin -= 1; yMax += 1; }
  const sx = (x) => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - pad.l - pad.r);
  const sy = (y) => cfg.invertY
    ? pad.t + ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b)
    : H - pad.b - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b);

  // Shaded war gaps if provided
  (cfg.warGaps || []).forEach((wg) => {
    const x1 = sx(wg.start), x2 = sx(wg.end);
    svg.appendChild(el('rect', { x: x1, y: pad.t, width: Math.max(4, x2 - x1), height: H - pad.t - pad.b, fill: 'var(--c-muted)', 'fill-opacity': 0.22 }));
    svg.appendChild(el('text', { x: (x1 + x2) / 2, y: pad.t + 12, 'text-anchor': 'middle', fill: 'var(--text-3)', 'font-size': 9 }, wg.label.split(' ')[0]));
  });

  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: sy(yv), y2: sy(yv), stroke: 'var(--c-grid)' }));
    svg.appendChild(el('text', { x: pad.l - 8, y: sy(yv) + 4, 'text-anchor': 'end', fill: 'var(--text-3)', 'font-size': 10, class: 'mono' }, yv.toFixed(cfg.yDecimals ?? 1)));
  }
  for (let i = 0; i <= 5; i++) {
    const xv = xMin + (i / 5) * (xMax - xMin);
    svg.appendChild(el('text', { x: sx(xv), y: H - 14, 'text-anchor': 'middle', fill: 'var(--text-3)', 'font-size': 10, class: 'mono' }, cfg.xFormat ? cfg.xFormat(xv) : Math.round(xv)));
  }
  if (cfg.xLabel) svg.appendChild(el('text', { x: (pad.l + W - pad.r) / 2, y: H - 1, 'text-anchor': 'middle', fill: 'var(--text-3)', 'font-size': 11 }, cfg.xLabel));

  series.forEach((s) => {
    if (!s.points.length) return;
    const d = s.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    if (s.area) svg.appendChild(el('path', { d: `${d} L${sx(s.points[s.points.length - 1].x)},${H - pad.b} L${sx(s.points[0].x)},${H - pad.b} Z`, fill: s.color, 'fill-opacity': 0.14 }));
    svg.appendChild(el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.strokeWidth || 2.2, 'stroke-dasharray': s.dashed ? '6 4' : null }));
    const last = s.points[s.points.length - 1];
    svg.appendChild(el('text', { x: Math.min(W - 4, sx(last.x) + 6), y: sy(last.y) + 4, fill: s.color, 'font-size': 11, 'font-weight': 600 }, (s.name || '').slice(0, 14)));
    const step = Math.max(1, Math.floor(s.points.length / 32));
    s.points.forEach((p, idx) => {
      if (idx % step !== 0 && idx !== s.points.length - 1) return;
      const dot = el('circle', { cx: sx(p.x), cy: sy(p.y), r: 3, fill: s.color });
      bindTip(dot, `<strong>${s.name}</strong><br><span class="mono">${p.label || p.x}: ${Number(p.y).toFixed(cfg.yDecimals ?? 1)}</span>`);
      svg.appendChild(dot);
    });
  });
  (cfg.annotations || []).forEach((a) => {
    const ax = sx(a.x), ay = sy(a.y);
    svg.appendChild(el('circle', { cx: ax, cy: ay, r: 4.5, fill: 'var(--accent)', stroke: 'var(--surface)', 'stroke-width': 1.5 }));
    svg.appendChild(el('text', { x: ax, y: Math.max(14, ay - 10), 'text-anchor': 'middle', fill: 'var(--accent)', 'font-size': 10, 'font-weight': 600 }, a.text));
  });
}

export function renderBarChart(container, cfg) {
  const W = Math.max(500, container.clientWidth || 640);
  const items = cfg.items || [];
  const horizontal = Boolean(cfg.horizontal);
  const H = cfg.height || (horizontal ? Math.max(220, items.length * 30 + 44) : 270);
  const svg = makeSvg(container, W, H, cfg.ariaLabel || 'Bar chart');
  if (!items.length) return;

  if (horizontal) {
    const pad = { t: 14, r: 58, b: 22, l: 150 };
    const vals = items.map((d) => Number(d.value));
    const vMin = vals.some((v) => v < 0) ? Math.min(0, ...vals) : 0;
    const vMax = Math.max(vals.some((v) => v < 0) ? 0 : 1e-6, ...vals);
    const sx = (v) => pad.l + ((v - vMin) / Math.max(1e-9, vMax - vMin)) * (W - pad.l - pad.r);
    const zx = sx(0);
    const rh = (H - pad.t - pad.b) / items.length;
    svg.appendChild(el('line', { x1: zx, x2: zx, y1: pad.t, y2: H - pad.b, stroke: 'var(--border-strong)' }));
    items.forEach((d, i) => {
      const y = pad.t + (i + 0.5) * rh;
      const col = d.color || PALETTE[0];
      svg.appendChild(el('text', { x: pad.l - 10, y: y + 4, 'text-anchor': 'end', fill: d.highlight ? 'var(--text)' : 'var(--text-2)', 'font-size': 11, 'font-weight': d.highlight ? 600 : 400 }, String(d.label).slice(0, 22)));
      if (cfg.lollipop) {
        svg.appendChild(el('line', { x1: zx, x2: sx(d.value), y1: y, y2: y, stroke: col, 'stroke-width': 2 }));
        const c = el('circle', { cx: sx(d.value), cy: y, r: 5, fill: col });
        bindTip(c, `<strong>${d.label}</strong><br><span class="mono">${d.value}${cfg.unit || ''}</span>${d.note ? `<br>${d.note}` : ''}`);
        svg.appendChild(c);
      } else {
        const r = el('rect', { x: Math.min(zx, sx(d.value)), y: y - rh * 0.32, width: Math.max(2, Math.abs(sx(d.value) - zx)), height: rh * 0.64, rx: 4, fill: col });
        bindTip(r, `<strong>${d.label}</strong><br><span class="mono">${d.value}${cfg.unit || ''}</span>${d.note ? `<br>${d.note}` : ''}`);
        svg.appendChild(r);
      }
      // Optional confidence band whisker
      if (d.ciLow !== undefined && d.ciHigh !== undefined) {
        svg.appendChild(el('line', { x1: sx(d.ciLow), x2: sx(d.ciHigh), y1: y, y2: y, stroke: '#FFFFFF', 'stroke-width': 2, 'stroke-opacity': 0.8 }));
      }
      svg.appendChild(el('text', { x: d.value >= 0 ? sx(d.value) + 6 : sx(d.value) - 6, y: y + 4, 'text-anchor': d.value >= 0 ? 'start' : 'end', fill: 'var(--text-2)', 'font-size': 11, class: 'mono' }, `${Number(d.value).toFixed(cfg.decimals ?? 1)}${cfg.unit || ''}`));
    });
    return;
  }

  const pad = { t: 20, r: 20, b: 40, l: 48 };
  const series = cfg.series || [{ name: 'Value', color: PALETTE[0], values: items.map((d) => d.value) }];
  const labels = cfg.labels || items.map((d) => d.label);
  const mx = Math.max(1e-6, ...series.flatMap((s) => s.values.map(Number)));
  const sy = (v) => H - pad.b - (v / mx) * (H - pad.t - pad.b);
  const gw = (W - pad.l - pad.r) / Math.max(1, labels.length);
  const bw = Math.max(5, (gw * 0.72) / series.length);
  labels.forEach((lbl, gi) => {
    const gx = pad.l + gi * gw + gw * 0.14;
    series.forEach((s, si) => {
      const v = Number(s.values[gi] || 0);
      const r = el('rect', { x: gx + si * bw, y: sy(v), width: Math.max(3, bw - 2), height: Math.max(1, (H - pad.b) - sy(v)), rx: 4, fill: s.color || PALETTE[si % PALETTE.length] });
      bindTip(r, `<strong>${lbl}</strong> (${s.name})<br><span class="mono">${v.toFixed(cfg.decimals ?? 1)}${cfg.unit || ''}</span>`);
      svg.appendChild(r);
    });
    svg.appendChild(el('text', { x: pad.l + (gi + 0.5) * gw, y: H - 14, 'text-anchor': 'middle', fill: 'var(--text-2)', 'font-size': 10 }, String(lbl).slice(0, 12)));
  });
}

export function renderRadarChart(container, metrics, series) {
  if (window.innerWidth < 640 && series.length) {
    renderBarChart(container, { horizontal: true, items: metrics.map((m, i) => ({ label: m, value: series[0].values[i], color: PALETTE[0] })), unit: '/100' });
    return;
  }
  const W = Math.max(460, container.clientWidth || 540), H = 330, cx = W / 2, cy = H / 2 + 6, R = Math.min(W, H) * 0.34;
  const svg = makeSvg(container, W, H, 'Radar comparison');
  const n = metrics.length;
  [0.25, 0.5, 0.75, 1].forEach((f) => {
    const pts = metrics.map((_, i) => { const a = (Math.PI * 2 * i) / n - Math.PI / 2; return `${(cx + Math.cos(a) * R * f).toFixed(1)},${(cy + Math.sin(a) * R * f).toFixed(1)}`; }).join(' ');
    svg.appendChild(el('polygon', { points: pts, fill: 'none', stroke: 'var(--c-grid)' }));
  });
  metrics.forEach((m, i) => {
    const a = (Math.PI * 2 * i) / n - Math.PI / 2;
    svg.appendChild(el('line', { x1: cx, y1: cy, x2: cx + Math.cos(a) * R, y2: cy + Math.sin(a) * R, stroke: 'var(--c-grid)' }));
    svg.appendChild(el('text', { x: cx + Math.cos(a) * (R + 20), y: cy + Math.sin(a) * (R + 18) + 4, 'text-anchor': Math.cos(a) > 0.2 ? 'start' : (Math.cos(a) < -0.2 ? 'end' : 'middle'), fill: 'var(--text-2)', 'font-size': 11 }, m));
  });
  series.forEach((s, si) => {
    const col = PALETTE[si % PALETTE.length];
    const pts = s.values.map((v, i) => { const a = (Math.PI * 2 * i) / n - Math.PI / 2; const r = (Math.max(0, Math.min(100, v)) / 100) * R; return `${(cx + Math.cos(a) * r).toFixed(1)},${(cy + Math.sin(a) * r).toFixed(1)}`; }).join(' ');
    const poly = el('polygon', { points: pts, fill: col, 'fill-opacity': 0.16, stroke: col, 'stroke-width': 2.2 });
    bindTip(poly, `<strong>${s.name}</strong><br>${metrics.map((m, i) => `${m}: <span class="mono">${s.values[i]}</span>`).join('<br>')}`);
    svg.appendChild(poly);
  });
}

export function renderHeatmap(container, cfg) {
  const rows = cfg.rows || [], cols = cfg.cols || [];
  const W = Math.max(500, container.clientWidth || 660), pad = { t: 24, r: 16, b: 34, l: cfg.leftPad || 120 };
  const ch = Math.min(34, Math.max(20, Math.floor(240 / Math.max(1, rows.length)))), H = pad.t + pad.b + rows.length * ch;
  const svg = makeSvg(container, W, H, 'Heatmap');
  if (!rows.length || !cols.length) return;
  const cw = (W - pad.l - pad.r) / cols.length;
  const vals = rows.flatMap((r) => r.values.filter((v) => v !== null && v !== undefined));
  const lo = cfg.vMin ?? Math.min(...vals, 0), hi = cfg.vMax ?? Math.max(...vals, 1);
  rows.forEach((r, ri) => {
    const y = pad.t + ri * ch;
    svg.appendChild(el('text', { x: pad.l - 8, y: y + ch * 0.65, 'text-anchor': 'end', fill: 'var(--text-2)', 'font-size': 11 }, String(r.name).slice(0, 18)));
    r.values.forEach((v, ci) => {
      const x = pad.l + ci * cw;
      const t = v === null || v === undefined ? -1 : (v - lo) / Math.max(1e-9, hi - lo);
      const fill = t < 0 ? 'var(--elevated)' : `rgba(242, 194, 48, ${(0.12 + 0.85 * t).toFixed(2)})`;
      const rect = el('rect', { x: x + 1, y: y + 1, width: Math.max(2, cw - 2), height: Math.max(2, ch - 2), rx: 3, fill });
      bindTip(rect, `<strong>${r.name}</strong> · ${cols[ci]}<br><span class="mono">${v ?? '—'}${cfg.unit || ''}</span>`);
      svg.appendChild(rect);
      if (cfg.showValues && v !== null && v !== undefined && cw > 26) {
        svg.appendChild(el('text', { x: x + cw / 2, y: y + ch * 0.65, 'text-anchor': 'middle', fill: 'var(--text)', 'font-size': 10, class: 'mono' }, Number(v).toFixed(cfg.decimals ?? 0)));
      }
    });
  });
  const stride = Math.max(1, Math.ceil(cols.length / 10));
  cols.forEach((c, ci) => { if (ci % stride === 0 || ci === cols.length - 1) svg.appendChild(el('text', { x: pad.l + (ci + 0.5) * cw, y: H - 10, 'text-anchor': 'middle', fill: 'var(--text-3)', 'font-size': 10, class: 'mono' }, String(c).slice(0, 10))); });
}

export function renderScatterChart(container, cfg) {
  const W = Math.max(500, container.clientWidth || 640), H = cfg.height || 290, pad = { t: 20, r: 24, b: 40, l: 54 };
  const svg = makeSvg(container, W, H, 'Scatter plot');
  const pts = cfg.points || [];
  if (!pts.length) return;
  const xs = pts.map((p) => Number(p.x)), ys = pts.map((p) => Number(p.y));
  const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
  const sx = (x) => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b);
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    svg.appendChild(el('line', { x1: pad.l, x2: W - pad.r, y1: sy(yv), y2: sy(yv), stroke: 'var(--c-grid)' }));
    svg.appendChild(el('text', { x: pad.l - 8, y: sy(yv) + 4, 'text-anchor': 'end', fill: 'var(--text-3)', 'font-size': 10, class: 'mono' }, yv.toFixed(cfg.yDecimals ?? 0)));
  }
  if (cfg.xLabel) svg.appendChild(el('text', { x: (pad.l + W - pad.r) / 2, y: H - 4, 'text-anchor': 'middle', fill: 'var(--text-3)', 'font-size': 11 }, cfg.xLabel));
  pts.forEach((p) => {
    const c = el('circle', { cx: sx(p.x), cy: sy(p.y), r: p.highlight ? 6 : 4, fill: p.color || PALETTE[(p.group || 0) % PALETTE.length], 'fill-opacity': 0.82 });
    bindTip(c, `<strong>${p.label || ''}</strong><br>${p.note || `<span class="mono">(${p.x}, ${p.y})</span>`}`);
    svg.appendChild(c);
  });
}

export function renderBoxPlot(container, groups) {
  const W = Math.max(500, container.clientWidth || 640), H = 270, pad = { t: 20, r: 20, b: 36, l: 48 };
  const svg = makeSvg(container, W, H, 'Box plot');
  const allV = groups.flatMap((g) => g.values || []);
  if (!allV.length) return;
  const yMin = Math.min(...allV) * 0.95, yMax = Math.max(...allV) * 1.05;
  const sy = (y) => H - pad.b - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - pad.t - pad.b);
  const cw = (W - pad.l - pad.r) / groups.length;
  groups.forEach((g, i) => {
    const vals = [...(g.values || [])].sort((a, b) => a - b);
    const cx = pad.l + (i + 0.5) * cw;
    svg.appendChild(el('text', { x: cx, y: H - 12, 'text-anchor': 'middle', fill: 'var(--text-2)', 'font-size': 10, class: 'mono' }, g.name));
    if (!vals.length) return;
    const q = (p) => vals[Math.min(vals.length - 1, Math.floor(p * vals.length))];
    const col = PALETTE[i % 3];
    svg.appendChild(el('line', { x1: cx, x2: cx, y1: sy(vals[vals.length - 1]), y2: sy(vals[0]), stroke: col, 'stroke-width': 1.5 }));
    const box = el('rect', { x: cx - 12, y: sy(q(0.75)), width: 24, height: Math.max(4, sy(q(0.25)) - sy(q(0.75))), rx: 3, fill: col, 'fill-opacity': 0.25, stroke: col, 'stroke-width': 1.8 });
    bindTip(box, `<strong>${g.name}</strong><br><span class="mono">Median: ${q(0.5).toFixed(1)} km/h</span>`);
    svg.appendChild(box);
    svg.appendChild(el('line', { x1: cx - 12, x2: cx + 12, y1: sy(q(0.5)), y2: sy(q(0.5)), stroke: col, 'stroke-width': 2.5 }));
  });
}

export function exportSvgToPng(container, filename = 'peloton-chart.png') {
  const svg = container.querySelector('svg');
  if (!svg) return;
  const blob = new Blob([new XMLSerializer().serializeToString(svg)], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const c = document.createElement('canvas'); c.width = 1200; c.height = 600;
    const ctx = c.getContext('2d'); ctx.fillStyle = '#121317'; ctx.fillRect(0, 0, c.width, c.height); ctx.drawImage(img, 0, 0, c.width, c.height);
    URL.revokeObjectURL(url);
    const a = document.createElement('a'); a.download = filename; a.href = c.toDataURL('image/png'); a.click();
  };
  img.src = url;
}

export function exportRowsToCsv(rows, filename = 'peloton-data.csv') {
  if (!rows || !rows.length) return;
  const cols = Object.keys(rows[0]);
  const lines = [cols.join(','), ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? '')).join(','))];
  const a = document.createElement('a'); a.download = filename; a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' })); a.click();
}
