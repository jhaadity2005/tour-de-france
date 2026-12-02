/* Page 5: Soft Computing Lab — Tabs A–E (Functions, Predictor, Dual Mamdani FIS, K-Means/SOM, Live SSE GA) */
import { api } from '/static/js/api.js';
import { ChartCard, DataBadge, SegmentedControl, SkeletonChart, StatCard, esc, wireChartCard } from '/static/js/components/ui.js';
import { evalMF, evaluateRiderTypeJS, evaluateStageDifficultyJS } from '/static/js/fuzzy_engine.js';
import { PALETTE, renderBarChart, renderHeatmap, renderLineChart, renderScatterChart } from '/static/vendor/peloton-charts.js';

const LAB_TABS = [
  { value: 'functions', label: 'A. Functions' },
  { value: 'predictor', label: 'B. Race Predictor' },
  { value: 'fuzzy', label: 'C. Dual Fuzzy FIS' },
  { value: 'clusters', label: 'D. Clustering & SOM' },
  { value: 'ga', label: 'E. GA Optimizer' },
];

export async function renderLab(root, params) {
  let tab = params.get('tab') || 'functions';
  if (!LAB_TABS.some((t) => t.value === tab)) tab = 'functions';

  root.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;margin-bottom:18px;">
      <div>
        <h1 class="page-question">How do soft computing models evaluate stages, riders, and races?</h1>
        <p class="page-lead" style="margin-bottom:0;">Chronological edition-split models with zero future leakage, instant Python/JS Mamdani parity, and honest per-era metrics.</p>
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn btn-sm" id="pel-exp-btn">Experiments</button>
        <button class="btn btn-sm" id="pel-cards-btn">Model Cards</button>
      </div>
    </div>
    <div style="margin-bottom:18px;">${SegmentedControl('pel-lab-tabs', LAB_TABS, tab)}</div>
    <div id="pel-lab-drawer" class="refine-drawer"></div>
    <div id="pel-lab-body">${SkeletonChart(300)}</div>
  `;

  const meta = await api.models();
  const dr = document.getElementById('pel-lab-drawer');
  document.getElementById('pel-exp-btn').addEventListener('click', () => {
    dr.innerHTML = `<h3>Experiment Log (Test: ${esc(meta.metrics?.split?.test_years || '—')})</h3><div class="table-wrap" style="margin-top:8px;"><table class="data-table"><thead><tr><th>Run</th><th>Model</th><th>Params</th><th class="num">ROC-AUC</th><th class="num">Log-Loss</th></tr></thead><tbody>${(meta.experiments || []).map((e) => `<tr><td class="mono">${esc(e.run_id)}</td><td><strong>${esc(e.model)}</strong></td><td class="caption mono">${esc(JSON.stringify(e.hyperparams))}</td><td class="num">${e.roc_auc}</td><td class="num">${e.log_loss}</td></tr>`).join('')}</tbody></table></div>`;
    dr.classList.toggle('open');
  });
  document.getElementById('pel-cards-btn').addEventListener('click', () => {
    dr.innerHTML = `<h3>Model Cards (Manifest v${esc(meta.manifest?.version || '—')})</h3><div class="grid grid-2" style="margin-top:8px;">${Object.values(meta.model_cards || {}).map((md) => `<div class="card" style="padding:12px;"><pre style="white-space:pre-wrap;font-family:var(--font-ui);font-size:12px;color:var(--text-2);margin:0;">${esc(md)}</pre></div>`).join('')}</div>`;
    dr.classList.toggle('open');
  });

  const openTab = async (t) => {
    const b = document.getElementById('pel-lab-body');
    b.innerHTML = SkeletonChart(280);
    if (t === 'functions') await tabFunctions(b);
    else if (t === 'predictor') await tabPredictor(b, meta);
    else if (t === 'fuzzy') await tabFuzzy(b, meta);
    else if (t === 'clusters') await tabClusters(b);
    else await tabGA(b, meta);
  };

  root.querySelectorAll('[data-seg-id="pel-lab-tabs"] .seg-btn').forEach((btn) => btn.addEventListener('click', () => {
    root.querySelectorAll('[data-seg-id="pel-lab-tabs"] .seg-btn').forEach((x) => x.classList.remove('active'));
    btn.classList.add('active');
    openTab(btn.dataset.segVal);
  }));
  await openTab(tab);
}

async function tabFunctions(body) {
  const fn = await api.functions();
  body.innerHTML = `
    <div style="margin-bottom:14px;">${SegmentedControl('pfn-fam', [
      { value: 'mf', label: 'Fuzzy Membership' }, { value: 'act', label: 'NN Activations' },
      { value: 'defuzz', label: 'Defuzzification' }, { value: 'cycling', label: 'Cycling Curves' },
      { value: 'ga', label: 'GA Landscape' },
    ], 'mf')}</div>
    <div id="pfn-host"></div>
  `;
  const draw = (fam) => {
    const h = document.getElementById('pfn-host');
    if (fam === 'mf') {
      let type = 'gaussmf', p1 = 50, p2 = 14, px = 64;
      h.innerHTML = `<div class="grid grid-12"><div class="span-4 card"><h3>Parameters</h3>
        <select id="pmf-t" class="select" style="width:100%;margin-bottom:10px;"><option value="gaussmf">Gaussian</option><option value="trimf">Triangular</option><option value="trapmf">Trapezoidal</option><option value="gbellmf">Generalized Bell</option><option value="sigmf">Sigmoidal</option></select>
        <label class="caption">Center: <strong class="mono" id="pl1">50</strong><input type="range" id="ps1" min="15" max="85" value="50" /></label>
        <label class="caption">Width: <strong class="mono" id="pl2">14</strong><input type="range" id="ps2" min="4" max="30" value="14" /></label>
        <label class="caption">Probe x: <strong class="mono" id="plx">64</strong><input type="range" id="psx" min="0" max="100" value="64" /></label>
        <div class="insight-callout" style="margin-top:12px;">μ(x) = <strong class="mono" style="color:var(--accent);" id="pmu">—</strong></div>
      </div><div class="span-8">${ChartCard({ id: 'pfn-mf', title: 'Fuzzy Membership Curve μ(x)', subtitle: 'Live membership function evaluation', badge: DataBadge('model'), insight: 'Drag parameters to see how linguistic sets overlap.' })}</div></div>`;
      const upd = () => {
        const spec = type === 'gaussmf' ? { type, params: [p1, p2] } : type === 'trimf' ? { type, params: [p1 - p2 * 1.4, p1, p1 + p2 * 1.4] } : type === 'trapmf' ? { type, params: [p1 - p2 * 1.6, p1 - p2 * 0.5, p1 + p2 * 0.5, p1 + p2 * 1.6] } : type === 'gbellmf' ? { type, params: [p2, 2.5, p1] } : { type, params: [p2 / 80, p1] };
        const mu = evalMF(px, spec);
        document.getElementById('pl1').textContent = p1; document.getElementById('pl2').textContent = p2; document.getElementById('plx').textContent = px; document.getElementById('pmu').textContent = mu.toFixed(4);
        renderLineChart(document.getElementById('canvas-pfn-mf'), { series: [{ name: type, color: PALETTE[0], area: true, points: Array.from({ length: 101 }, (_, i) => ({ x: i, y: evalMF(i, spec) })) }], annotations: [{ x: px, y: mu, text: `μ=${mu.toFixed(2)}` }], yMin: 0, yMax: 1.05, yDecimals: 2 });
      };
      document.getElementById('pmf-t').addEventListener('change', (e) => { type = e.target.value; upd(); });
      document.getElementById('ps1').addEventListener('input', (e) => { p1 = Number(e.target.value); upd(); });
      document.getElementById('ps2').addEventListener('input', (e) => { p2 = Number(e.target.value); upd(); });
      document.getElementById('psx').addEventListener('input', (e) => { px = Number(e.target.value); upd(); });
      upd(); wireChartCard('pfn-mf');
    } else if (fam === 'act') {
      h.innerHTML = ChartCard({ id: 'pfn-act', title: 'Neural Activations: Sigmoid, Tanh & ReLU', subtitle: 'Fetched live from /api/functions', badge: DataBadge('model'), insight: 'ReLU powers the hidden layers of the Dual-Head Race Predictor; Sigmoid outputs calibrated probabilities.' });
      renderLineChart(document.getElementById('canvas-pfn-act'), {
        series: [
          { name: 'Sigmoid', color: PALETTE[0], points: fn.activations.x.map((x, i) => ({ x, y: fn.activations.sigmoid.y[i] })) },
          { name: 'Tanh', color: PALETTE[1], points: fn.activations.x.map((x, i) => ({ x, y: fn.activations.tanh.y[i] })) },
          { name: 'Sigmoid deriv', color: PALETTE[2], dashed: true, points: fn.activations.x.map((x, i) => ({ x, y: fn.activations.sigmoid.dy[i] })) },
        ], xLabel: 'z', yDecimals: 2,
      });
      wireChartCard('pfn-act');
    } else if (fam === 'defuzz') {
      const fo = fn.fuzzy_ops;
      h.innerHTML = ChartCard({ id: 'pfn-df', title: 'Centroid vs Bisector vs Mean of Maxima', subtitle: `Centroid=${fo.centroid} · Bisector=${fo.bisector} · MoM=${fo.mom}`, badge: DataBadge('model'), insight: 'Centroid integrates the full aggregated fuzzy area for smooth difficulty scores.' });
      renderLineChart(document.getElementById('canvas-pfn-df'), {
        series: [{ name: 'Aggregated', color: PALETTE[0], area: true, points: fo.x.map((x, i) => ({ x, y: fo.aggregated[i] })) }],
        annotations: [{ x: fo.centroid, y: 0.72, text: `Centroid ${fo.centroid}` }, { x: fo.bisector, y: 0.52, text: `Bisector ${fo.bisector}` }, { x: fo.mom, y: 0.90, text: `MoM ${fo.mom}` }],
        yMin: 0, yMax: 1.05, yDecimals: 2,
      });
      wireChartCard('pfn-df');
    } else if (fam === 'cycling') {
      h.innerHTML = ChartCard({ id: 'pfn-cyc', title: 'Climb Gradient → Difficulty & Points Classification Curves', subtitle: 'Logistic gradient severity curve alongside flat vs mountain points tables', badge: DataBadge('derived'), insight: 'Gradients above 8% drive steep non-linear increases in stage selectivity.' });
      renderLineChart(document.getElementById('canvas-pfn-cyc'), {
        series: [{ name: 'Gradient Difficulty (0–100)', color: PALETTE[0], area: true, points: fn.cycling.gradient_pct.map((g, i) => ({ x: g, y: fn.cycling.difficulty_curve[i] })) }],
        xLabel: 'Average Climb Gradient (%)', yDecimals: 0,
      });
      wireChartCard('pfn-cyc');
    } else {
      h.innerHTML = ChartCard({ id: 'pfn-ga', title: 'GA Fitness Landscape', subtitle: 'Multimodal weight-space explored via tournament selection, crossover & mutation', badge: DataBadge('model'), insight: 'Mutation allows escaping local optima when optimizing Stage Difficulty weights.' });
      renderLineChart(document.getElementById('canvas-pfn-ga'), { series: [{ name: 'Fitness', color: PALETTE[0], area: true, points: fn.ga_landscape.x.map((x, i) => ({ x, y: fn.ga_landscape.fitness[i] })) }], yDecimals: 2 });
      wireChartCard('pfn-ga');
    }
  };
  body.querySelectorAll('[data-seg-id="pfn-fam"] .seg-btn').forEach((b) => b.addEventListener('click', () => {
    body.querySelectorAll('[data-seg-id="pfn-fam"] .seg-btn').forEach((x) => x.classList.remove('active'));
    b.classList.add('active'); draw(b.dataset.segVal);
  }));
  draw('mf');
}

async function tabPredictor(body, meta) {
  body.innerHTML = `
    <div class="notice-banner" style="margin-bottom:16px;"><strong>Education &amp; analytics only — not betting advice.</strong> Predictions use strictly pre-stage features with 90% model-spread uncertainty whiskers.</div>
    <div class="card" style="margin-bottom:18px;display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;">
      <label class="caption">Edition Year<input type="number" id="pr-yr" class="input mono" value="2025" min="1950" max="2026" style="width:100px;display:block;margin-top:4px;" /></label>
      <label class="caption">After Stage #<input type="number" id="pr-st" class="input mono" value="12" min="1" max="21" style="width:90px;display:block;margin-top:4px;" /></label>
      <label class="caption">Prediction Mode<select id="pr-mode" class="select" style="display:block;margin-top:4px;"><option value="gc">GC Podium Probability</option><option value="stage">Stage Top-5 Probability</option></select></label>
      <button id="pr-run" class="btn btn-primary">Run Prediction</button>
    </div>
    <div id="pr-out"></div>
    <div class="grid grid-2" style="margin-top:20px;">
      ${ChartCard({ id: 'pr-era', title: 'Per-era held-out ROC-AUC (incl. 2026 forward test)', subtitle: 'Evaluated chronologically without shuffling', badge: DataBadge('model'), insight: 'Reporting accuracy by era exposes structural differences between historical and modern editions.' })}
      ${ChartCard({ id: 'pr-imp', title: 'Global permutation feature importance', subtitle: 'Increase in test log-loss when feature is shuffled', badge: DataBadge('model'), insight: 'Pre-stage GC rank, GC time gap, and remaining mountain km drive podium forecasts.' })}
    </div>
  `;

  renderBarChart(document.getElementById('canvas-pr-era'), {
    items: (meta.metrics?.by_era || []).map((e, i) => ({ label: e.decade, value: e.roc_auc, color: PALETTE[i % 3] })),
    decimals: 3,
  });
  wireChartCard('pr-era', { getCsvRows: () => meta.metrics?.by_era || [] });

  renderBarChart(document.getElementById('canvas-pr-imp'), {
    horizontal: true,
    items: (meta.metrics?.permutation_importance || []).slice(0, 8).map((r) => ({ label: r.feature, value: r.importance, color: PALETTE[1] })),
    decimals: 4,
  });
  wireChartCard('pr-imp', { getCsvRows: () => meta.metrics?.permutation_importance || [] });

  const run = async () => {
    const res = await api.predict({ year: Number(document.getElementById('pr-yr').value), stage_number: Number(document.getElementById('pr-st').value), mode: document.getElementById('pr-mode').value });
    const p = res.prediction;
    document.getElementById('pr-out').innerHTML = `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <h3>Top Contenders — ${res.edition_year} Stage ${res.stage.stage_number} (${esc(res.stage.stage_type.toUpperCase())})</h3>
          ${DataBadge('model', p.mode === 'gc' ? 'GC Podium Ensemble' : 'Stage Top-5 MLP')}
        </div>
        <div id="pr-bars"></div>
        <p class="caption" style="margin-top:10px;"><strong>Model limits:</strong> ${esc(p.model_limits)}</p>
      </div>
    `;
    renderBarChart(document.getElementById('pr-bars'), {
      horizontal: true,
      items: (p.contenders || []).map((c, i) => ({
        label: `#${c.pre_gc_rank} ${c.name}`,
        value: +(c.prob * 100).toFixed(1),
        ciLow: +(c.ci_low * 100).toFixed(1),
        ciHigh: +(c.ci_high * 100).toFixed(1),
        color: i < 3 ? PALETTE[0] : PALETTE[1],
        highlight: i === 0,
        note: `90% band: ${(c.ci_low * 100).toFixed(1)}% – ${(c.ci_high * 100).toFixed(1)}% · MLP ${(c.models.mlp * 100).toFixed(1)}%`,
      })),
      unit: '%', decimals: 1,
    });
  };
  document.getElementById('pr-run').addEventListener('click', run);
  await run();
}

async function tabFuzzy(body, meta) {
  const params = meta.fuzzy_params;
  const stState = { distance_km: 195, elevation_gain_m: 4200, steepest_grad: 9.2, climbs_last_30km: 2, race_fatigue: 16, weather: 40 };
  const rtState = { mountain: 88, tt: 80, sprint: 42, puncheur: 76, consistency: 85 };

  body.innerHTML = `
    <div class="grid grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <h3>1. Stage Difficulty Mamdani FIS</h3>
          ${DataBadge('model', 'Instant JS = Python')}
        </div>
        ${Object.entries(params.stage_difficulty.inputs).map(([k, sp]) => `
          <label class="caption" style="display:block;margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;"><span>${esc(sp.label)}</span><strong class="mono" id="sd-v-${k}">${stState[k]} ${esc(sp.unit)}</strong></div>
            <input type="range" id="sd-s-${k}" min="${sp.min}" max="${sp.max}" step="${k === 'steepest_grad' ? 0.1 : 1}" value="${stState[k]}" />
          </label>
        `).join('')}
        <div class="insight-callout" style="margin:12px 0;">Difficulty Score: <strong class="mono" id="sd-score" style="color:var(--accent);font-size:18px;">—</strong> (<strong id="sd-cls">—</strong>)</div>
        <div id="sd-rules-box"></div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <h3>2. Rider Type Mamdani FIS</h3>
          ${DataBadge('model', 'Multi-Degree Output')}
        </div>
        ${Object.entries(params.rider_type.inputs).map(([k, sp]) => `
          <label class="caption" style="display:block;margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;"><span>${esc(sp.label)}</span><strong class="mono" id="rt-v-${k}">${rtState[k]}</strong></div>
            <input type="range" id="rt-s-${k}" min="0" max="100" value="${rtState[k]}" />
          </label>
        `).join('')}
        <div class="insight-callout" style="margin:12px 0;">Primary Type: <strong id="rt-cls" style="color:var(--accent);font-size:18px;">—</strong></div>
        <div id="rt-shares-box"></div>
      </div>
    </div>
  `;

  const updSD = () => {
    const res = evaluateStageDifficultyJS(params, stState);
    document.getElementById('sd-score').textContent = res.score.toFixed(1);
    document.getElementById('sd-cls').textContent = res.difficulty_class;
    renderBarChart(document.getElementById('sd-rules-box'), {
      horizontal: true,
      items: res.fired_rules.filter((r) => r.strength > 0).slice(0, 5).map((r) => ({ label: `${r.id} → ${r.consequent}`, value: r.strength, color: PALETTE[0], note: r.text })),
      decimals: 2, height: 180,
    });
  };
  const updRT = () => {
    const res = evaluateRiderTypeJS(params, rtState);
    document.getElementById('rt-cls').textContent = res.primary_type;
    renderBarChart(document.getElementById('rt-shares-box'), {
      horizontal: true,
      items: Object.entries(res.type_shares_pct).map(([k, v], i) => ({ label: k, value: v, color: PALETTE[i % 5] })),
      unit: '%', height: 190,
    });
  };
  Object.entries(params.stage_difficulty.inputs).forEach(([k, sp]) => {
    document.getElementById(`sd-s-${k}`).addEventListener('input', (e) => { stState[k] = Number(e.target.value); document.getElementById(`sd-v-${k}`).textContent = `${stState[k]} ${sp.unit}`; updSD(); });
  });
  Object.keys(params.rider_type.inputs).forEach((k) => {
    document.getElementById(`rt-s-${k}`).addEventListener('input', (e) => { rtState[k] = Number(e.target.value); document.getElementById(`rt-v-${k}`).textContent = rtState[k]; updRT(); });
  });
  updSD(); updRT();
}

async function tabClusters(body) {
  let eraMin = 1903;
  const draw = async () => {
    const cl = await api.clusters(eraMin, 2026);
    body.innerHTML = `
      <div class="card" style="margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
        <label class="caption">Era Filter (Active from <strong class="mono">${eraMin}</strong>–2026)<input type="range" id="pcl-era" min="1903" max="2015" step="5" value="${eraMin}" style="width:180px;margin-left:10px;" /></label>
        <span class="badge badge-model mono">k=${cl.best_k} · Silhouette ${cl.best_silhouette} · SOM QE ${cl.som?.quantization_error} · Fuzzy Agreement ${cl.fuzzy_agreement_pct}%</span>
      </div>
      <div class="grid grid-2">
        ${ChartCard({ id: 'pcl-pca', title: '2D PCA Rider-Type Clusters (K-Means++)', subtitle: 'Hover any rider to compare K-Means cluster vs Fuzzy Rider Type', badge: DataBadge('model'), insight: `K-Means++ and Mamdani Fuzzy Classifier agree on ${cl.fuzzy_agreement_pct}% of riders.` })}
        ${ChartCard({ id: 'pcl-som', title: 'Kohonen SOM 6×6 U-Matrix & Fuzzy Agreement', subtitle: 'Toggle between topological U-Matrix, Elbow/Silhouette, and Agreement Matrix', badge: DataBadge('model'), viewOptions: [{ value: 'umatrix', label: 'SOM U-Matrix' }, { value: 'agree', label: 'K-Means vs Fuzzy' }, { value: 'sil', label: 'Silhouette' }], insight: 'Brighter U-Matrix cells highlight boundaries separating Climbers, Sprinters, and All-Rounders.' })}
      </div>
    `;
    document.getElementById('pcl-era').addEventListener('change', (e) => { eraMin = Number(e.target.value); draw(); });
    renderScatterChart(document.getElementById('canvas-pcl-pca'), {
      points: (cl.points || []).map((p) => ({ x: p.pca_x, y: p.pca_y, group: p.cluster_id, label: p.name, note: `K-Means: ${p.cluster_name} | Fuzzy: ${p.fuzzy_type} | ${p.nationality}` })),
      xLabel: 'Principal Component 1',
    });
    wireChartCard('pcl-pca', { getCsvRows: () => cl.points || [] });

    const drawRight = (m) => {
      const c = document.getElementById('canvas-pcl-som');
      if (m === 'sil') {
        renderLineChart(c, { series: [{ name: 'Silhouette', color: PALETTE[1], points: (cl.k_selection || []).map((k) => ({ x: k.k, y: k.silhouette })) }], xLabel: 'k', yDecimals: 3 });
      } else if (m === 'agree') {
        const am = cl.fuzzy_agreement_matrix || {};
        const cols = ['Climber', 'Sprinter', 'Time-Trialist', 'Puncheur', 'All-Rounder'];
        renderHeatmap(c, { cols, rows: Object.entries(am).map(([k, v]) => ({ name: k, values: cols.map((cc) => v[cc] || 0) })), showValues: true, leftPad: 110 });
      } else {
        const um = cl.som?.u_matrix || [];
        renderHeatmap(c, { cols: um[0]?.map((_, i) => `C${i + 1}`) || [], rows: um.map((row, ri) => ({ name: `R${ri + 1}`, values: row })), showValues: true, decimals: 2, leftPad: 48 });
      }
    };
    drawRight('umatrix');
    wireChartCard('pcl-som', { onViewChange: drawRight });
  };
  await draw();
}

async function tabGA(body, meta) {
  const init = meta.ga_summary || {};
  body.innerHTML = `
    <div class="card" style="margin-bottom:18px;display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;">
      <label class="caption">Population<input type="number" id="pga-pop" class="input mono" value="26" style="width:85px;display:block;margin-top:4px;" /></label>
      <label class="caption">Generations<input type="number" id="pga-gen" class="input mono" value="20" style="width:85px;display:block;margin-top:4px;" /></label>
      <label class="caption">Mutation<input type="number" id="pga-mut" class="input mono" value="0.18" step="0.02" style="width:85px;display:block;margin-top:4px;" /></label>
      <button id="pga-run" class="btn btn-primary">Run GA (Live SSE)</button>
      <span id="pga-st" class="caption mono">Loaded pre-trained Stage Difficulty GA</span>
    </div>
    <div class="grid grid-2">
      ${ChartCard({ id: 'pga-curve', title: 'GA Spearman fitness over generations', subtitle: 'Correlating Stage Difficulty Index with observed leader time spreads', badge: DataBadge('model', 'Live SSE'), insight: `GA Spearman ${init.comparison?.ga?.spearman_fitness ?? '—'} vs Hand-Tuned ${init.comparison?.hand_tuned?.spearman_fitness ?? '—'}.` })}
      ${ChartCard({ id: 'pga-w', title: 'Evolved vs hand-tuned Stage Difficulty weights', subtitle: 'Distance, Elevation, Final Climb, Altitude, Fatigue', badge: DataBadge('model'), insight: 'Elevation gain and final-30km climb density dominate stage selectivity.' })}
    </div>
  `;

  const paint = (res) => {
    const h = res.history || [];
    if (h.length) renderLineChart(document.getElementById('canvas-pga-curve'), { series: [{ name: 'Best', color: PALETTE[0], points: h.map((x) => ({ x: x.generation, y: x.best_fitness })) }, { name: 'Mean', color: PALETTE[1], dashed: true, points: h.map((x) => ({ x: x.generation, y: x.mean_fitness })) }], xLabel: 'Generation', yDecimals: 3 });
    if (res.best_weights && res.hand_tuned_weights) {
      const ks = Object.keys(res.best_weights);
      renderBarChart(document.getElementById('canvas-pga-w'), { labels: ks, series: [{ name: 'GA Evolved', color: PALETTE[0], values: ks.map((k) => res.best_weights[k]) }, { name: 'Hand-Tuned', color: PALETTE[1], values: ks.map((k) => res.hand_tuned_weights[k]) }], decimals: 2 });
    }
  };
  if (init.history?.length) paint(init);
  wireChartCard('pga-curve'); wireChartCard('pga-w');

  document.getElementById('pga-run').addEventListener('click', async () => {
    const live = [];
    document.getElementById('pga-st').textContent = 'Streaming generations...';
    await api.streamGA(
      { population_size: Number(document.getElementById('pga-pop').value), generations: Number(document.getElementById('pga-gen').value), mutation_rate: Number(document.getElementById('pga-mut').value) },
      (g) => { live.push(g); document.getElementById('pga-st').textContent = `Gen ${g.generation}: ${g.best_fitness}`; renderLineChart(document.getElementById('canvas-pga-curve'), { series: [{ name: 'Best', color: PALETTE[0], points: live.map((x) => ({ x: x.generation, y: x.best_fitness })) }], xLabel: 'Generation', yDecimals: 3 }); },
      (fin) => { document.getElementById('pga-st').textContent = `Done · Spearman ${fin.comparison.ga.spearman_fitness}`; paint(fin); }
    );
  });
}
