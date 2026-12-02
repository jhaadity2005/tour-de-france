/* Exact JavaScript mirror of `ml/peloton_ml/fuzzy.py` (Stage Difficulty & Rider Type Mamdani FIS). */

export function trimf(x, [a, b, c]) {
  let y = 0;
  if (b > a && x > a && x < b) y = (x - a) / (b - a);
  else if (c > b && x > b && x < c) y = (c - x) / (c - b);
  if (x === b) y = 1.0;
  return Math.max(0, Math.min(1, y));
}
export function trapmf(x, [a, b, c, d]) {
  let y = 0;
  if (b > a && x > a && x < b) y = (x - a) / (b - a);
  else if (x >= b && x <= c) y = 1.0;
  else if (d > c && x > c && x < d) y = (d - x) / (d - c);
  return Math.max(0, Math.min(1, y));
}
export function gaussmf(x, [m, s]) { return Math.exp(-0.5 * ((x - m) / Math.max(s, 1e-6)) ** 2); }
export function gbellmf(x, [a, b, c]) { return 1 / (1 + Math.pow(Math.abs((x - c) / Math.max(Math.abs(a), 1e-6)), 2 * b)); }
export function sigmf(x, [a, c]) { return 1 / (1 + Math.exp(-a * (x - c))); }

export function evalMF(x, spec) {
  if (spec.type === 'trimf') return trimf(x, spec.params);
  if (spec.type === 'trapmf') return trapmf(x, spec.params);
  if (spec.type === 'gaussmf') return gaussmf(x, spec.params);
  if (spec.type === 'gbellmf') return gbellmf(x, spec.params);
  if (spec.type === 'sigmf') return sigmf(x, spec.params);
  return 0;
}

export function defuzzify(u, agg, method = 'centroid') {
  const tot = agg.reduce((a, b) => a + b, 0);
  if (tot <= 1e-12) return u.reduce((a, b) => a + b, 0) / u.length;
  if (method === 'centroid') return u.reduce((s, x, i) => s + x * agg[i], 0) / tot;
  if (method === 'bisector') {
    let acc = 0;
    for (let i = 0; i < agg.length; i++) { acc += agg[i]; if (acc >= tot / 2) return u[i]; }
    return u[u.length - 1];
  }
  const mx = Math.max(...agg);
  const pts = u.filter((_, i) => Math.abs(agg[i] - mx) <= 1e-9);
  return pts.reduce((a, b) => a + b, 0) / Math.max(1, pts.length);
}

export function evaluateStageDifficultyJS(params, inputs, method = 'centroid') {
  const sd = params.stage_difficulty;
  const uSpec = sd.output_universe;
  const u = [];
  for (let x = uSpec.min; x <= uSpec.max + 1e-9; x += uSpec.step) u.push(Math.round(x * 1000) / 1000);
  const mems = {};
  for (const [v, spec] of Object.entries(sd.inputs)) {
    const val = Math.max(spec.min, Math.min(spec.max, Number(inputs[v] ?? (spec.min + spec.max) / 2)));
    mems[v] = {};
    for (const [sn, ms] of Object.entries(spec.sets)) mems[v][sn] = Math.round(evalMF(val, ms) * 1e6) / 1e6;
  }
  const outMFs = {};
  for (const [k, spec] of Object.entries(sd.output_sets)) outMFs[k] = u.map((x) => evalMF(x, spec));
  const agg = new Array(u.length).fill(0);
  const fired = [];
  for (const r of sd.rules) {
    const degs = Object.entries(r.antecedents).map(([v, lbl]) => mems[v][lbl]);
    const st = (r.op || 'AND') === 'AND' ? Math.min(...degs) : Math.max(...degs);
    if (st > 0) for (let i = 0; i < u.length; i++) agg[i] = Math.max(agg[i], Math.min(st, outMFs[r.consequent][i]));
    fired.push({ id: r.id, text: r.text, consequent: r.consequent, strength: Math.round(st * 1e6) / 1e6 });
  }
  fired.sort((a, b) => (b.strength - a.strength) || a.id.localeCompare(b.id));
  const score = Math.round(defuzzify(u, agg, method) * 1e4) / 1e4;
  let cls = 'Moderate', best = -1;
  for (const [k, spec] of Object.entries(sd.output_sets)) { const d = evalMF(score, spec); if (d > best) { best = d; cls = k; } }
  return {
    score, difficulty_class: cls,
    defuzz_comparison: { centroid: score, bisector: Math.round(defuzzify(u, agg, 'bisector') * 1e4) / 1e4, mom: Math.round(defuzzify(u, agg, 'mom') * 1e4) / 1e4 },
    fired_rules: fired, aggregated_curve: { x: u, y: agg.map((y) => Math.round(y * 1e4) / 1e4) },
  };
}

export function evaluateRiderTypeJS(params, inputs) {
  const rt = params.rider_type;
  const mems = {};
  for (const [v, spec] of Object.entries(rt.inputs)) {
    const val = Math.max(spec.min, Math.min(spec.max, Number(inputs[v] ?? 50)));
    mems[v] = {};
    for (const [sn, ms] of Object.entries(spec.sets)) mems[v][sn] = Math.round(evalMF(val, ms) * 1e6) / 1e6;
  }
  const strengths = { Climber: 0, Sprinter: 0, 'Time-Trialist': 0, Puncheur: 0, 'All-Rounder': 0 };
  const fired = [];
  for (const r of rt.rules) {
    const degs = Object.entries(r.antecedents).map(([v, lbl]) => mems[v][lbl]);
    const st = (r.op || 'AND') === 'AND' ? Math.min(...degs) : Math.max(...degs);
    strengths[r.consequent] = Math.max(strengths[r.consequent], st);
    fired.push({ id: r.id, text: r.text, consequent: r.consequent, strength: Math.round(st * 1e6) / 1e6 });
  }
  let tot = Object.values(strengths).reduce((a, b) => a + b, 0);
  if (tot <= 1e-9) { strengths['All-Rounder'] = 1; tot = 1; }
  const shares = {};
  let primary = 'All-Rounder', best = -1;
  for (const [k, v] of Object.entries(strengths)) {
    shares[k] = Math.round((v / tot) * 1000) / 10;
    if (shares[k] > best) { best = shares[k]; primary = k; }
  }
  fired.sort((a, b) => (b.strength - a.strength) || a.id.localeCompare(b.id));
  return { primary_type: primary, type_shares_pct: shares, fired_rules: fired };
}
