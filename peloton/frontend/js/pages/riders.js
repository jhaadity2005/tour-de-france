/* Page 3: Riders — Directory + Profile (Jersey Days, Career Timeline, Stage-Type Heatmap, Fuzzy Rider Type) */
import { api } from '/static/js/api.js';
import { ChartCard, DataBadge, FilterBar, JerseyDot, SkeletonChart, StatCard, esc, renderVirtualTable, wireChartCard } from '/static/js/components/ui.js';
import { PALETTE, renderBarChart, renderLineChart } from '/static/vendor/peloton-charts.js';

export async function renderRiders(root, params) {
  const id = params.get('id');
  if (id) { await renderRiderProfile(root, id); return; }

  let q = '', sort = 'stage_wins';
  root.innerHTML = `
    <h1 class="page-question">Which riders excelled across mountains, sprints, and time trials?</h1>
    <p class="page-lead">Browse canonical rider profiles, jersey days, fuzzy rider-type classifications, and career timelines.</p>
    ${FilterBar(`
      <input type="search" id="r-q" class="input" placeholder="Search rider name..." style="min-width:240px;" />
      <select id="r-sort" class="select">
        <option value="stage_wins">Sort: Stage Wins</option>
        <option value="gc_wins">Sort: GC Titles</option>
        <option value="yellow_days">Sort: Yellow Jersey Days</option>
        <option value="name">Sort: Name (A–Z)</option>
      </select>
    `)}
    <div class="card" id="r-table-host">${SkeletonChart(280)}</div>
  `;

  const load = async () => {
    const res = await api.riders({ q, sort_by: sort, page: 1, page_size: 40 });
    renderVirtualTable(document.getElementById('r-table-host'), {
      columns: [
        { key: 'name', label: 'Rider', render: (r) => `<strong>${esc(r.name)}</strong>` },
        { key: 'nationality', label: 'Nation' },
        { key: 'tours_started', label: 'Tours', num: true, render: (r) => `${r.tours_finished}/${r.tours_started}` },
        { key: 'gc_wins_official', label: 'GC Titles', num: true, render: (r) => `<span style="color:var(--accent);font-weight:600;">${r.gc_wins_official}</span>` },
        { key: 'stage_wins', label: 'Stage Wins', num: true },
        { key: 'yellow_days', label: 'Yellow', num: true, render: (r) => `${r.yellow_days}d` },
        { key: 'mountain_strength', label: 'Mtn', num: true },
        { key: 'tt_strength', label: 'TT', num: true },
      ],
      rows: res.items || [],
      onRowClick: (r) => { location.hash = `#/riders?id=${encodeURIComponent(r.rider_id)}`; },
    });
  };
  document.getElementById('r-q').addEventListener('input', (e) => { q = e.target.value; load(); });
  document.getElementById('r-sort').addEventListener('change', (e) => { sort = e.target.value; load(); });
  await load();
}

async function renderRiderProfile(root, riderId) {
  root.innerHTML = SkeletonChart(300);
  const d = await api.rider(riderId);
  const r = d.rider, fz = d.fuzzy_type;

  root.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:20px;">
      <div>
        <div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;">
          <a href="#/riders" class="btn btn-sm">&larr; All Riders</a>
          ${DataBadge('model', `Fuzzy Type: ${fz.primary_type}`)}
          ${DataBadge('simulated')}
        </div>
        <h1 class="page-question" style="margin-bottom:4px;">${esc(r.name)}</h1>
        <p class="page-lead" style="margin-bottom:0;">${esc(r.nationality)} · Active ${r.first_year}–${r.last_year} · ${r.tours_finished}/${r.tours_started} Tours finished</p>
      </div>
      <a href="#/compare?ids=${encodeURIComponent(r.rider_id)}" class="btn btn-sm btn-primary">Compare Rider</a>
    </div>

    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:20px;">
      ${JerseyDot('yellow', r.yellow_days)} ${JerseyDot('green', r.green_days)} ${JerseyDot('polka', r.polka_days)} ${JerseyDot('white', r.white_days)}
    </div>

    <div class="grid grid-4" style="margin-bottom:24px;">
      ${StatCard({ label: 'GC Titles / Podiums', value: `${r.gc_wins_official} / ${r.gc_podiums}`, sub: `Best GC Rank: #${r.best_gc_rank}` })}
      ${StatCard({ label: 'Stage Wins', value: r.stage_wins, sub: `Attack Rate: ${r.attack_rate}% top-5` })}
      ${StatCard({ label: 'Consistency Score', value: `${r.consistency}%`, sub: 'Top-10 stage finish rate' })}
      ${StatCard({ label: 'Fuzzy Rider Profile', value: esc(fz.primary_type), sub: Object.entries(fz.type_shares_pct).filter(([, v]) => v > 0).map(([k, v]) => `${k} ${v}%`).join(' · ') })}
    </div>

    <div class="grid grid-2">
      ${ChartCard({ id: 'r-career', title: 'Career GC rank by edition', subtitle: 'Lower rank (#1 at top) indicates stronger general classification finish', badge: DataBadge('simulated'), insight: `Best finish #${r.best_gc_rank} across ${r.tours_started} Tour appearances.` })}
      ${ChartCard({ id: 'r-profile', title: 'Strength profile by stage type (0–100)', subtitle: 'Flat/Sprint, Hilly/Puncheur, Mountain, and Time-Trial strengths', badge: DataBadge('model'), insight: `Top fuzzy rule: ${fz.fired_rules?.[0]?.text || '—'}` })}
    </div>
  `;

  const tl = (d.career_timeline || []).filter((e) => e.gc_rank);
  if (tl.length) {
    renderLineChart(document.getElementById('canvas-r-career'), {
      series: [{ name: r.name, color: PALETTE[0], points: tl.map((e) => ({ x: e.year, y: e.gc_rank, label: `${e.year}: #${e.gc_rank}` })) }],
      invertY: true, xLabel: 'Edition', yDecimals: 0,
    });
  }
  wireChartCard('r-career', { getCsvRows: () => d.career_timeline || [] });

  renderBarChart(document.getElementById('canvas-r-profile'), {
    horizontal: true,
    items: (d.stage_type_profile || []).map((s, i) => ({ label: s.type, value: s.score, color: PALETTE[i % 4] })),
    unit: '/100',
  });
  wireChartCard('r-profile', { getCsvRows: () => d.stage_type_profile || [] });
}
