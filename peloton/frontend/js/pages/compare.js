/* Page 4: Compare & Dominance — 10-Question View-as Matrix, Derived VAM, Raw vs Era-Normalized Dominance */
import { api } from '/static/js/api.js';
import { ChartCard, CompareTray, DataBadge, SegmentedControl, SkeletonChart, esc, wireChartCard } from '/static/js/components/ui.js';
import { PALETTE, renderBarChart, renderBoxPlot, renderHeatmap, renderLineChart, renderRadarChart, renderScatterChart } from '/static/vendor/peloton-charts.js';

export async function renderCompare(root, params) {
  root.innerHTML = `<h1 class="page-question">How do riders, teams, and nations compare across eras?</h1>${SkeletonChart(300)}`;
  const [rList, domNorm] = await Promise.all([api.riders({ page: 1, page_size: 40, sort_by: 'gc_wins' }), api.dominance('normalized')]);
  const allR = rList.items || [];
  let ids = (params.get('ids') || '').split(',').map((x) => x.trim()).filter(Boolean);
  if (ids.length < 2 && allR.length >= 2) ids = [allR[0].rider_id, allR[1].rider_id];
  ids = [...new Set(ids)].slice(0, 4);

  const cmp = await api.compare(ids);
  const riders = cmp.riders || [];
  let domMode = 'normalized';

  const picker = `<select id="c-add" class="select"><option value="">+ Add rider (max 4)</option>${allR.filter((r) => !ids.includes(r.rider_id)).map((r) => `<option value="${esc(r.rider_id)}">${esc(r.name)} (${esc(r.nationality)})</option>`).join('')}</select>`;

  root.innerHTML = `
    <h1 class="page-question">How do ${riders.map((r) => esc(r.name)).join(' vs ')} compare across eras?</h1>
    <p class="page-lead">Every comparison question displays one recommended default chart with a "View as" switcher, PNG/CSV export, and explicit badges for derived VAM and simulated data.</p>
    ${CompareTray(riders, picker)}

    <div class="grid grid-2" style="margin-bottom:24px;">
      ${ChartCard({ id: 'c-radar', title: '1. Overall 8-metric rider profile (0–100)', subtitle: 'Stage Wins, GC Podiums, Mountain, TT, Sprint, Consistency, Attack Rate, Longevity', why: 'Radar shows all-rounder balance vs specialist peaks.', badge: DataBadge('simulated'), viewOptions: [{ value: 'radar', label: 'Radar' }, { value: 'bar', label: 'Grouped Bar' }], insight: `${riders[0]?.name} vs ${riders[1]?.name} across 8 normalized cycling dimensions.` })}
      ${ChartCard({ id: 'c-wf', title: '2. Stage-type advantage waterfall (Rider A − Rider B)', subtitle: 'Positive = Rider A edge · Negative = Rider B edge', why: 'Diverging bars isolate where time is gained or lost by terrain.', badge: DataBadge('simulated'), insight: 'Mountain and Time Trial deltas typically decide General Classification.' })}
    </div>

    <div class="grid grid-2" style="margin-bottom:24px;">
      ${ChartCard({ id: 'c-vam', title: '3. Climbing gradient vs derived climbing rate (VAM)', subtitle: 'VAM = elevation_gain_m / (climb_time_sec / 3600) · Never models watts', why: 'Scatter plots derived climbing speed against gradient severity.', formula: 'VAM (m/h) = Elevation Gain (m) / Climb Duration (hours)', badge: DataBadge('derived', 'Estimated, derived'), insight: 'Steeper gradients allow higher vertical ascent rates (VAM) due to lower aerodynamic drag.' })}
      ${ChartCard({ id: 'c-spd', title: '4. Winner average speed across decades', subtitle: 'Distribution of edition winning speeds (km/h) per decade', why: 'Box plots show both median speed rise and within-decade dispersion.', badge: DataBadge('simulated'), viewOptions: [{ value: 'box', label: 'Box Plot' }, { value: 'line', label: 'Median Trend' }], insight: 'Winning speed climbed steadily across the 20th and 21st centuries.' })}
    </div>

    <div class="grid grid-2" style="margin-bottom:24px;">
      ${ChartCard({ id: 'c-nat', title: '5. Nation dominance by stage wins', subtitle: 'Top cycling nations aggregated across decades', badge: DataBadge('simulated'), insight: 'France, Belgium, Italy, and Spain anchor historical volume while Slovenia and Denmark surge in modern eras.' })}
      ${ChartCard({ id: 'c-era-hm', title: '6. Stage-type mix across decades', subtitle: 'Calendar-style heatmap of stage count by terrain × decade', badge: DataBadge('simulated'), insight: 'Modern editions balance mountain selectivity with fewer ultra-long flat stages.' })}
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <h2>Dominance Index Leaderboard</h2>
        ${SegmentedControl('dom-m', [{ value: 'normalized', label: 'Era-Normalized' }, { value: 'raw', label: 'Raw Index' }], domMode)}
      </div>
      <div id="dom-rank-canvas"></div>
    </div>
  `;

  document.getElementById('c-add')?.addEventListener('change', (e) => { if (e.target.value) location.hash = `#/compare?ids=${[...ids, e.target.value].slice(0, 4).join(',')}`; });
  root.querySelectorAll('[data-remove-rider]').forEach((b) => b.addEventListener('click', () => { const nxt = ids.filter((x) => x !== b.dataset.removeRider); if (nxt.length >= 2) location.hash = `#/compare?ids=${nxt.join(',')}`; }));

  const drawRadar = (v) => v === 'bar'
    ? renderBarChart(document.getElementById('canvas-c-radar'), { labels: cmp.radar.metrics, series: cmp.radar.series.map((s, i) => ({ name: s.name, color: PALETTE[i], values: s.values })) })
    : renderRadarChart(document.getElementById('canvas-c-radar'), cmp.radar.metrics, cmp.radar.series);
  drawRadar('radar');
  wireChartCard('c-radar', { onViewChange: drawRadar, getCsvRows: () => cmp.radar.series });

  renderBarChart(document.getElementById('canvas-c-wf'), {
    horizontal: true,
    items: (cmp.waterfall || []).map((w) => ({ label: w.stage_type, value: w.delta_score, color: w.delta_score >= 0 ? PALETTE[0] : PALETTE[1] })),
    unit: ' pts',
  });
  wireChartCard('c-wf', { getCsvRows: () => cmp.waterfall || [] });

  renderScatterChart(document.getElementById('canvas-c-vam'), {
    points: (cmp.vam_scatter || []).map((v) => ({ x: v.gradient_pct, y: v.derived_vam_mh, label: `${v.year} (${v.stage_id})`, color: PALETTE[2], note: `Grad ${v.gradient_pct}% · Derived VAM ${v.derived_vam_mh} m/h` })),
    xLabel: 'Steepest Climb Gradient (%)',
  });
  wireChartCard('c-vam', { getCsvRows: () => cmp.vam_scatter || [] });

  const drawSpd = (v) => {
    const c = document.getElementById('canvas-c-spd');
    if (v === 'line') {
      renderLineChart(c, { series: [{ name: 'Median km/h', color: PALETTE[0], points: cmp.speed_by_decade.map((d, i) => ({ x: i, y: d.speeds.reduce((a, b) => a + b, 0) / d.speeds.length, label: d.decade })) }], xFormat: (i) => cmp.speed_by_decade[Math.round(i)]?.decade || '' });
    } else {
      renderBoxPlot(c, cmp.speed_by_decade.slice(-8).map((d) => ({ name: d.decade, values: d.speeds })));
    }
  };
  drawSpd('box');
  wireChartCard('c-spd', { onViewChange: drawSpd, getCsvRows: () => cmp.speed_by_decade });

  // Nation totals
  const natTot = {};
  (domNorm.nation_decade || []).forEach((n) => { natTot[n.nationality] = (natTot[n.nationality] || 0) + n.stage_wins; });
  const natItems = Object.entries(natTot).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([k, v], i) => ({ label: k, value: v, color: i === 0 ? PALETTE[0] : PALETTE[1] }));
  renderBarChart(document.getElementById('canvas-c-nat'), { horizontal: true, items: natItems, decimals: 0 });
  wireChartCard('c-nat', { getCsvRows: () => natItems });

  // Stage type x decade heatmap
  const decs = [...new Set((domNorm.stage_type_decade || []).map((x) => x.decade))].sort().slice(-8);
  const stTypes = ['flat', 'hilly', 'mountain', 'itt'];
  const hmRows = stTypes.map((st) => ({
    name: st.toUpperCase(),
    values: decs.map((dec) => domNorm.stage_type_decade.find((x) => x.stage_type === st && x.decade === dec)?.stage_count ?? 0),
  }));
  renderHeatmap(document.getElementById('canvas-c-era-hm'), { cols: decs.map((d) => `${d}s`), rows: hmRows, showValues: true, leftPad: 90 });
  wireChartCard('c-era-hm', { getCsvRows: () => domNorm.stage_type_decade });

  const drawDom = async (m) => {
    const dm = m === 'normalized' ? domNorm : await api.dominance('raw');
    renderBarChart(document.getElementById('dom-rank-canvas'), {
      horizontal: true, lollipop: true,
      items: dm.top_dominant_riders.slice(0, 12).map((r, i) => ({ label: `${r.name} (${r.nationality})`, value: r.dominance_score, color: i < 3 ? PALETTE[0] : PALETTE[1], highlight: i === 0, note: `${r.gc_wins_official} GC · ${r.stage_wins} stages` })),
    });
  };
  drawDom('normalized');
  root.querySelectorAll('[data-seg-id="dom-m"] .seg-btn').forEach((b) => b.addEventListener('click', () => {
    root.querySelectorAll('[data-seg-id="dom-m"] .seg-btn').forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    drawDom(b.dataset.segVal);
  }));
}
