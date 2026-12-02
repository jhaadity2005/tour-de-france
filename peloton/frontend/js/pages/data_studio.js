/* Page 6: Data Studio — Dataset Library, Chunked CSV/Parquet/GPX Upload Wizard, Quality Dashboard */
import { api } from '/static/js/api.js';
import { ChartCard, DataBadge, InsightCallout, JobProgress, SkeletonChart, UploadDropzone, esc, wireChartCard } from '/static/js/components/ui.js';
import { PALETTE, renderBarChart } from '/static/vendor/peloton-charts.js';

export async function renderDataStudio(root) {
  root.innerHTML = `<h1 class="page-question">How do I ingest open cycling datasets or GPX stage routes?</h1>${SkeletonChart(260)}`;
  const datasets = await api.datasets();
  const dsId = datasets[0]?.dataset_id || 'sim_peloton_1903_2026_v1';
  let quality = null;
  try { quality = await api.quality(dsId); } catch (_) {}

  root.innerHTML = `
    <h1 class="page-question">How do I ingest open cycling datasets or GPX stage routes?</h1>
    <p class="page-lead">Drag and drop CSV, JSON, Excel, Parquet, or GPX files in chunks, map columns, inspect data quality, and retrain in Google Colab.</p>
    <div class="grid grid-12" style="margin-bottom:24px;">
      <div class="span-7 card">
        <h2>Upload Wizard (CSV / Parquet / GPX)</h2>
        ${UploadDropzone('pel-dz')}
        <div id="pel-up-prog" style="margin-top:12px;"></div>
        <div id="pel-up-map" style="margin-top:12px;"></div>
      </div>
      <div class="span-5 card">
        <h2>Dataset Library &amp; Provenance</h2>
        ${datasets.map((d) => `<div style="padding:10px 0;border-bottom:1px solid var(--border);"><div style="display:flex;justify-content:space-between;gap:8px;"><strong style="font-size:13px;">${esc(d.name)}</strong>${d.is_simulated ? DataBadge('simulated') : DataBadge('real')}</div><div class="caption mono">${Number(d.row_count).toLocaleString()} rows · ${d.editions_count} editions (${d.year_min}–${d.year_max})</div></div>`).join('')}
        <div style="margin-top:14px;">
          <h3>Colab Training Pack</h3>
          <p class="caption">Upload <code class="mono">colab/peloton_colab_training.zip</code> to Google Colab, run notebooks 00–07, and unzip <code class="mono">peloton_artifacts.zip</code> into <code class="mono">artifacts/</code>.</p>
        </div>
      </div>
    </div>
    ${quality ? `<div class="grid grid-2" style="margin-bottom:24px;">
      ${ChartCard({ id: 'pds-cov', title: 'Per-edition stage coverage (1903–2026)', subtitle: `${quality.total_rows.toLocaleString()} stages · ${quality.duplicate_rows} duplicates`, badge: DataBadge('simulated', 'Quality Audit'), insight: 'War gaps (1915–18, 1940–46) and early 6-stage editions are preserved accurately.' })}
      ${ChartCard({ id: 'pds-miss', title: 'Missing value rate by column (%)', subtitle: 'Streaming chunked completeness audit', badge: DataBadge('model'), insight: 'Zero silent imputation: missingness is surfaced transparently.' })}
    </div>` : ''}
    ${InsightCallout('Peloton supports LeTourDataSet (1903–2026), TidyTuesday, Kaggle Apache 2.0 cycling datasets, and OpenStreetMap GPX files. Never scrapes ProCyclingStats.', 'Ethical Open Data')}
  `;

  if (quality) {
    const cov = (quality.per_edition_coverage || []).filter((_, i) => i % 4 === 0);
    renderBarChart(document.getElementById('canvas-pds-cov'), { items: cov.map((c) => ({ label: String(c.year), value: c.count, color: PALETTE[0] })), decimals: 0 });
    wireChartCard('pds-cov', { getCsvRows: () => quality.per_edition_coverage || [] });
    const miss = Object.entries(quality.missing_by_column || {}).map(([k, v]) => ({ label: k, value: v.missing_pct, color: PALETTE[1] })).slice(0, 8);
    renderBarChart(document.getElementById('canvas-pds-miss'), { horizontal: true, items: miss, unit: '%' });
    wireChartCard('pds-miss', { getCsvRows: () => miss });
  }

  const dz = document.getElementById('pel-dz'), inp = document.getElementById('pel-dz-input');
  dz.addEventListener('click', () => inp.click());
  dz.addEventListener('dragover', (e) => { e.preventDefault(); });
  dz.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files?.[0]) handleUpload(e.dataTransfer.files[0]); });
  inp.addEventListener('change', () => { if (inp.files?.[0]) handleUpload(inp.files[0]); });

  async function handleUpload(file) {
    const prog = document.getElementById('pel-up-prog'), mapHost = document.getElementById('pel-up-map');
    const up = await api.uploadChunked(file, (pct) => { prog.innerHTML = JobProgress({ label: `Uploading ${file.name}`, pct, status: pct === 100 ? 'uploaded' : 'uploading' }); });
    mapHost.innerHTML = `<div class="card card-elevated"><h3>Preview: ${esc(up.filename)}</h3><div class="caption mono" style="margin-bottom:10px;">Columns: ${esc((up.columns || []).join(', '))}</div><button id="pel-go-ing" class="btn btn-primary btn-sm">Start Background Ingest</button></div>`;
    document.getElementById('pel-go-ing').addEventListener('click', async () => {
      const j = await api.ingestDataset(up.dataset_id, { dataset_name: file.name });
      prog.innerHTML = JobProgress({ label: `Ingesting ${file.name}`, pct: 100, status: j.status });
    });
  }
}
