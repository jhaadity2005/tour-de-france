/* Front Page: Editions & Stages — Biker Merch Hero, Clean-Loop Edition Picker, Synced Map + Elevation Profile, GC Story */
import { api } from '/static/js/api.js';
import { ChartCard, DataBadge, FilterBar, JerseyDot, SegmentedControl, SkeletonChart, StatCard, esc, wireChartCard } from '/static/js/components/ui.js';
import { PALETTE, renderLineChart, renderSyncedMapAndProfile } from '/static/vendor/peloton-charts.js';

export async function renderEditions(root, params) {
  const allEds = await api.editions();
  let year = Number(params.get('year') || allEds[0]?.year || 2025);
  let clsMode = params.get('classification') || 'official';
  const heroSrc = window.__PELOTON_HERO_IMG__ || '/static/assets/hero-cyclist.jpg';

  const loadEdition = async () => {
    root.innerHTML = `${SkeletonChart(300)}`;
    const edData = await api.edition(year, clsMode);
    const ed = edData.edition;
    const stages = edData.stages || [];
    const defaultStage = stages.find((s) => s.stage_type === 'mountain') || stages[0];
    let stageDetail = defaultStage ? await api.stage(defaultStage.stage_id) : null;
    const winnerName = clsMode === 'original' ? ed.winner_original_name : ed.winner_official_name;

    root.innerHTML = `
      <!-- Front-Page Biker Hero Banner (Tour Merch Palette) -->
      <section class="biker-hero">
        <div class="biker-hero-copy">
          <div class="merch-stripe">
            <span class="merch-bar" style="background:var(--jersey-yellow);"></span>
            <span class="merch-bar" style="background:var(--jersey-green);"></span>
            <span class="merch-bar" style="background:var(--jersey-polka);"></span>
            <span class="caption mono" style="margin-left:6px;color:var(--accent);letter-spacing:0.08em;">1903–2026 · 113 EDITIONS</span>
          </div>
          <h1 class="page-question" style="color:#FFFFFF;">How did the ${year} Tour unfold on the road?</h1>
          <p class="page-lead" style="color:#B0B6C6;margin-bottom:18px;">
            Clean-loop analytics across every stage, mountain climb, GC time gap, and explainable soft computing model.
          </p>
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
            <a href="#/lab?tab=predictor" class="btn btn-primary btn-sm">Open Race Predictor</a>
            <a href="#/lab?tab=fuzzy" class="btn btn-sm" style="background:#1E212B;color:#FFFFFF;">Dual Fuzzy Lab</a>
            <a href="#/riders" class="btn btn-sm" style="background:#1E212B;color:#FFFFFF;">Explore Riders</a>
          </div>
        </div>
        <div class="biker-hero-media">
          <img src="${heroSrc}" alt="Road cyclist in yellow jersey sprinting on a carbon road bike" />
        </div>
      </section>

      ${FilterBar(`
        <select id="ed-yr" class="select">
          ${allEds.map((e) => `<option value="${e.year}" ${e.year === year ? 'selected' : ''}>Edition ${e.year}${e.result_amended ? ' (Amended)' : ''}${e.stages_completed < e.stages_scheduled ? ` (${e.stages_completed}/${e.stages_scheduled})` : ''}</option>`).join('')}
        </select>
        ${SegmentedControl('ed-cls', [{ value: 'official', label: 'Official' }, { value: 'original', label: 'As Originally Recorded' }], clsMode)}
        ${ed.result_amended ? DataBadge('amended', 'Result amended') : ''}
        ${ed.stages_completed < ed.stages_scheduled ? DataBadge('amended', `${year} edition: ${ed.stages_completed} of ${ed.stages_scheduled} stages`) : ''}
      `)}

      ${ed.result_amended ? `<div class="notice-banner" style="margin-bottom:18px;"><strong>Classification Notice (${year}):</strong> ${esc(ed.amended_note)}. Viewing <strong>${esc(clsMode)}</strong> standings.</div>` : ''}

      <div class="grid grid-4" style="margin-bottom:24px;">
        ${StatCard({ label: `GC Winner (${clsMode})`, value: esc(winnerName), sub: `${ed.rule_set} · ${ed.team_format} teams`, badge: ed.result_amended ? DataBadge('amended') : DataBadge('simulated') })}
        ${StatCard({ label: 'Total Distance', value: `${Math.round(ed.total_distance_km).toLocaleString()} km`, sub: `${ed.stages_completed} stages · ${ed.mountain_stages} mountain` })}
        ${StatCard({ label: 'Winner Avg Speed', value: `${ed.winner_avg_speed_kmh} km/h`, sub: `${ed.finishers} finishers / ${ed.entrants} entrants` })}
        ${StatCard({ label: 'Jersey Winners', value: `${(edData.classifications || []).length} Jerseys`, sub: (edData.classifications || []).map((c) => `${c.classification_type}: ${c.winner_name}`).join(' · ').slice(0, 64) })}
      </div>

      <!-- Synced StageMap + ElevationProfile -->
      <div class="card" style="margin-bottom:24px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
          <div>
            <h2 style="margin-bottom:2px;" id="st-title">Stage ${stageDetail?.stage.stage_number ?? '—'}: ${esc(stageDetail?.stage.start_city)} → ${esc(stageDetail?.stage.finish_city)}</h2>
            <div class="caption mono" id="st-meta">${stageDetail ? `${stageDetail.stage.stage_type.toUpperCase()} · ${stageDetail.stage.distance_km} km · +${stageDetail.stage.elevation_gain_m} m · Fuzzy Difficulty ${stageDetail.difficulty.score.toFixed(1)} (${stageDetail.difficulty.difficulty_class})` : ''}</div>
          </div>
          <select id="st-picker" class="select">
            ${stages.map((s) => `<option value="${esc(s.stage_id)}" ${s.stage_id === defaultStage?.stage_id ? 'selected' : ''}>Stage ${s.stage_number} (${s.stage_type}) · Diff ${s.difficulty_score}</option>`).join('')}
          </select>
        </div>
        <div class="grid grid-2">
          <div><div class="caption" style="margin-bottom:6px;">Route Map (hover elevation profile to trace rider position)</div><div id="stage-map-box"></div></div>
          <div><div class="caption" style="margin-bottom:6px;">Elevation Profile &amp; Climb Categories</div><div id="stage-prof-box"></div></div>
        </div>
        <div style="margin-top:16px;" id="stage-res-table"></div>
      </div>

      <!-- GC Story + Final GC -->
      <div class="grid grid-12">
        <div class="span-7">
          ${ChartCard({
            id: 'ed-gc-story',
            title: `GC time gap to leader across ${year} stages`,
            subtitle: 'Minutes behind yellow jersey after each stage (top 6 contenders)',
            why: 'Multi-line time-gap curves reveal exact mountain & ITT stages where the GC swung.',
            badge: DataBadge('simulated'),
            insight: '0.0 min tracks the race leader stage by stage.',
          })}
        </div>
        <div class="span-5 card">
          <h3>Final GC Standings (${esc(clsMode)})</h3>
          <div class="table-wrap" style="max-height:330px;overflow-y:auto;">
            <table class="data-table">
              <thead><tr><th>#</th><th>Rider</th><th class="num">Time</th><th class="num">Gap</th></tr></thead>
              <tbody>
                ${(edData.final_gc || []).slice(0, 12).map((r) => `
                  <tr style="cursor:pointer;" onclick="location.hash='#/riders?id=${encodeURIComponent(r.rider_id)}'">
                    <td class="num">${r.rank === 0 ? 'VAC' : r.rank}</td>
                    <td><strong>${esc(r.name)}</strong></td>
                    <td class="num">${esc(r.time_str)}</td>
                    <td class="num" style="color:var(--accent);">${esc(r.gap_str)}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    const drawStage = (sd) => {
      if (!sd) return;
      document.getElementById('st-title').textContent = `Stage ${sd.stage.stage_number}: ${sd.stage.start_city} → ${sd.stage.finish_city}`;
      document.getElementById('st-meta').textContent = `${sd.stage.stage_type.toUpperCase()} · ${sd.stage.distance_km} km · +${sd.stage.elevation_gain_m} m · Avg ${sd.stage.avg_speed_kmh} km/h · Fuzzy Difficulty ${sd.difficulty.score.toFixed(1)} (${sd.difficulty.difficulty_class})`;
      renderSyncedMapAndProfile(document.getElementById('stage-map-box'), document.getElementById('stage-prof-box'), sd.route_coords, sd.stage.climbs || [], sd.stage);
      document.getElementById('stage-res-table').innerHTML = `
        <div class="table-wrap" style="max-height:220px;overflow-y:auto;">
          <table class="data-table">
            <thead><tr><th>#</th><th>Rider</th><th class="num">Time</th><th class="num">Gap</th><th class="num">Derived VAM ${DataBadge('derived', 'Est')}</th></tr></thead>
            <tbody>
              ${(sd.results || []).slice(0, 8).map((r) => `<tr><td class="num">${r.rank}</td><td><strong>${esc(r.name)}</strong></td><td class="num">${esc(r.time_str)}</td><td class="num">${esc(r.gap_str)}</td><td class="num">${r.derived_vam_mh ? `${r.derived_vam_mh} m/h` : '—'}</td></tr>`).join('')}
            </tbody>
          </table>
        </div>
      `;
    };
    drawStage(stageDetail);

    renderLineChart(document.getElementById('canvas-ed-gc-story'), {
      series: (edData.gc_story || []).map((g, i) => ({ name: g.name, color: PALETTE[i % PALETTE.length], points: g.series.map((p) => ({ x: p.stage, y: p.gap_min, label: `Stage ${p.stage}` })) })),
      xLabel: 'Stage #', yLabel: 'Gap (min)', yDecimals: 1,
    });
    wireChartCard('ed-gc-story', { getCsvRows: () => edData.final_gc || [] });

    document.getElementById('ed-yr').addEventListener('change', (e) => { year = Number(e.target.value); loadEdition(); });
    root.querySelectorAll('[data-seg-id="ed-cls"] .seg-btn').forEach((b) => b.addEventListener('click', () => { clsMode = b.dataset.segVal; loadEdition(); }));
    document.getElementById('st-picker').addEventListener('change', async (e) => { stageDetail = await api.stage(e.target.value); drawStage(stageDetail); });
  };

  await loadEdition();
}
