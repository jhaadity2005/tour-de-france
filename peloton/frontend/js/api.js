/* Peloton API Client */
async function req(url, opts = {}) {
  const r = await fetch(url, { headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) }, ...opts });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export const api = {
  overview: () => req('/api/overview'),
  search: (q) => req(`/api/search?q=${encodeURIComponent(q)}`),
  editions: () => req('/api/editions'),
  edition: (yr, cls = 'official') => req(`/api/editions/${yr}?classification=${cls}`),
  stage: (id) => req(`/api/stages/${encodeURIComponent(id)}`),
  riders: (p = {}) => req(`/api/riders?${new URLSearchParams(p).toString()}`),
  rider: (id) => req(`/api/riders/${encodeURIComponent(id)}`),
  compare: (ids) => req(`/api/compare?ids=${encodeURIComponent(ids.join(','))}`),
  dominance: (mode = 'normalized') => req(`/api/dominance?mode=${mode}`),
  models: () => req('/api/models'),
  functions: () => req('/api/functions'),
  clusters: (eraMin = 1903, eraMax = 2026) => req(`/api/clusters?era_min=${eraMin}&era_max=${eraMax}`),
  predict: (body) => req('/api/predict', { method: 'POST', body: JSON.stringify(body) }),
  datasets: () => req('/api/datasets'),
  quality: (id) => req(`/api/datasets/${encodeURIComponent(id)}/quality`),
  mapDataset: (id, m) => req(`/api/datasets/${encodeURIComponent(id)}/map`, { method: 'POST', body: JSON.stringify(m) }),
  ingestDataset: (id, body) => req(`/api/datasets/${encodeURIComponent(id)}/ingest`, { method: 'POST', body: JSON.stringify(body) }),
  jobStatus: (id) => req(`/api/jobs/${encodeURIComponent(id)}`),
  cancelJob: (id) => req(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  async uploadChunked(file, onProg, chunkBytes = 512 * 1024) {
    const total = Math.max(1, Math.ceil(file.size / chunkBytes));
    let dsId = '', last = null;
    for (let i = 0; i < total; i++) {
      const fd = new FormData();
      fd.append('file', file.slice(i * chunkBytes, (i + 1) * chunkBytes), file.name);
      if (dsId) fd.append('dataset_id', dsId);
      fd.append('chunk_index', String(i));
      fd.append('total_chunks', String(total));
      const r = await fetch('/api/datasets/upload', { method: 'POST', body: fd });
      last = await r.json();
      dsId = last.dataset_id;
      if (onProg) onProg(Math.round(((i + 1) / total) * 100), last);
    }
    return last;
  },
  async streamGA(payload, onGen, onDone) {
    const res = await fetch('/api/ga/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...payload, stream: true }) });
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const blocks = buf.split('\n\n'); buf = blocks.pop() || '';
      for (const b of blocks) {
        let ev = 'message', ds = '';
        for (const l of b.split('\n')) { if (l.startsWith('event:')) ev = l.slice(6).trim(); if (l.startsWith('data:')) ds += l.slice(5).trim(); }
        if (!ds) continue;
        const parsed = JSON.parse(ds);
        if (ev === 'generation' && onGen) onGen(parsed);
        if (ev === 'complete' && onDone) onDone(parsed);
      }
    }
  },
};
