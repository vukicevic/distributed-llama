#pragma once

static const char *RADIANCE_DASHBOARD_HTML = R"RADIANCE_HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Radiance // distributed-llama Telemetry</title>
<style>
:root {
  --bg: #07090f;
  --bg-grad: radial-gradient(ellipse 80% 45% at 50% -10%, rgba(245,158,11,0.11), transparent 65%),
             radial-gradient(ellipse 55% 40% at 85% 0%, rgba(34,211,238,0.08), transparent 60%);
  --panel: rgba(14, 19, 30, 0.88);
  --panel-hi: rgba(20, 27, 42, 0.92);
  --border: rgba(255, 255, 255, 0.075);
  --border-hi: rgba(245, 158, 11, 0.35);
  --text: #e6edf7;
  --muted: #7c8aa5;
  --dim: #4c5870;
  --amber: #f59e0b;
  --amber-glow: rgba(245, 158, 11, 0.35);
  --cyan: #22d3ee;
  --cyan-glow: rgba(34, 211, 238, 0.3);
  --emerald: #10b981;
  --violet: #a78bfa;
  --rose: #fb7185;
  --mono: ui-monospace, "JetBrains Mono", "Fira Code", SFMono-Regular, Menlo, Consolas, monospace;
  --sans: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: var(--bg); color: var(--text); font-family: var(--sans); min-height: 100vh; }
body { background-image: var(--bg-grad); background-attachment: fixed; padding: 14px 18px 28px; }
.wrap { max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }

/* Header */
.topbar {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  padding: 12px 16px; border-radius: 12px; background: var(--panel); border: 1px solid var(--border);
  backdrop-filter: blur(10px);
}
.brand { display: flex; align-items: center; gap: 12px; }
.orb {
  width: 12px; height: 12px; border-radius: 50%; background: var(--amber);
  box-shadow: 0 0 12px var(--amber), 0 0 24px var(--amber-glow);
}
.brand-title { font-weight: 700; letter-spacing: 0.14em; font-size: 13px; text-transform: uppercase; color: #fff; }
.brand-title span { color: var(--amber); }
.brand-sub { font-family: var(--mono); font-size: 11px; color: var(--muted); }
.pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pill {
  font-family: var(--mono); font-size: 11px; padding: 4px 9px; border-radius: 999px;
  background: rgba(255,255,255,0.04); border: 1px solid var(--border); color: var(--text);
  display: inline-flex; align-items: center; gap: 6px; font-variant-numeric: tabular-nums;
}
.pill.state-idle { color: var(--muted); }
.pill.state-prefill { color: var(--amber); border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.1); }
.pill.state-decoding { color: var(--emerald); border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.12); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.state-decoding .dot, .state-prefill .dot { animation: pulse 1.1s infinite ease-in-out; box-shadow: 0 0 8px currentColor; }
@keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.8); } }
.pill.accent-cyan { color: var(--cyan); border-color: rgba(34,211,238,0.3); }
.pill.accent-amber { color: var(--amber); border-color: rgba(245,158,11,0.3); }
.pill.accent-violet { color: var(--violet); border-color: rgba(167,139,250,0.3); }
.actions { display: flex; align-items: center; gap: 8px; }
.btn {
  font-family: var(--mono); font-size: 11px; padding: 6px 11px; border-radius: 8px;
  background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--text);
  cursor: pointer; text-decoration: none; transition: all .15s;
}
.btn:hover { border-color: var(--border-hi); background: rgba(245,158,11,0.1); color: #fff; }
.btn.active { border-color: var(--emerald); color: var(--emerald); background: rgba(16,185,129,0.1); }

/* KPI Grid */
.kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 1180px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .kpis { grid-template-columns: 1fr; } }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px 16px; position: relative; overflow: hidden;
}
.card::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, transparent, var(--card-accent, var(--amber)), transparent);
  opacity: 0.65;
}
.card.c-cyan { --card-accent: var(--cyan); }
.card.c-amber { --card-accent: var(--amber); }
.card.c-violet { --card-accent: var(--violet); }
.card.c-emerald { --card-accent: var(--emerald); }
.card.c-rose { --card-accent: var(--rose); }
.kpi-label {
  font-size: 10.5px; letter-spacing: 0.11em; text-transform: uppercase; color: var(--muted);
  display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;
}
.kpi-val {
  font-family: var(--mono); font-size: 28px; font-weight: 700; line-height: 1.1;
  font-variant-numeric: tabular-nums; color: #fff;
}
.kpi-val .unit { font-size: 13px; font-weight: 500; color: var(--muted); margin-left: 4px; }
.kpi-sub {
  margin-top: 8px; font-family: var(--mono); font-size: 11px; color: var(--muted);
  display: flex; justify-content: space-between; gap: 6px; font-variant-numeric: tabular-nums;
}
.kpi-sub b { color: var(--text); font-weight: 600; }
.bar-track { height: 5px; border-radius: 99px; background: rgba(255,255,255,0.07); margin-top: 9px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; transition: width .25s ease; }

/* KV Gauge inside KPI card */
.kv-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.ring-wrap { position: relative; width: 58px; height: 58px; flex-shrink: 0; }
.ring-wrap svg { transform: rotate(-90deg); width: 58px; height: 58px; }
.ring-pct {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--emerald);
}

/* Charts & Middle grids */
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }
.panel-hdr {
  display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px;
}
.panel-title { font-size: 11px; font-weight: 700; letter-spacing: 0.11em; text-transform: uppercase; color: var(--muted); }
.legend { display: flex; align-items: center; gap: 12px; font-family: var(--mono); font-size: 11px; color: var(--muted); }
.leg-item { display: inline-flex; align-items: center; gap: 5px; }
.leg-sw { width: 9px; height: 3px; border-radius: 2px; display: inline-block; }
.chart-box { position: relative; width: 100%; height: 190px; }
canvas { width: 100%; height: 100%; display: block; }

/* Histogram */
.hist-list { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.hist-row {
  display: grid; grid-template-columns: 56px 1fr 122px; align-items: center; gap: 10px;
  font-family: var(--mono); font-size: 11.5px; font-variant-numeric: tabular-nums;
}
.hist-track { height: 14px; border-radius: 4px; background: rgba(255,255,255,0.05); overflow: hidden; }
.hist-fill {
  height: 100%; border-radius: 4px;
  background: linear-gradient(90deg, rgba(167,139,250,0.45), var(--violet));
  transition: width .25s ease;
}
.hist-meta { text-align: right; color: var(--muted); }
.hist-meta b { color: var(--text); }

/* Cluster Nodes */
.nodes-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 640px) { .nodes-grid { grid-template-columns: 1fr; } }
.node-card {
  background: rgba(255,255,255,0.028); border: 1px solid var(--border); border-radius: 9px;
  padding: 10px 12px; font-family: var(--mono); font-size: 11px; font-variant-numeric: tabular-nums;
}
.node-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
.node-name { font-weight: 700; color: #fff; font-size: 12px; display: flex; align-items: center; gap: 6px; }
.node-role { font-size: 10px; color: var(--cyan); background: rgba(34,211,238,0.1); padding: 2px 6px; border-radius: 4px; }
.node-stat { display: flex; justify-content: space-between; color: var(--muted); margin-top: 5px; }
.node-stat b { color: var(--text); }
.mini-bar { height: 4px; border-radius: 99px; background: rgba(255,255,255,0.07); margin-top: 3px; overflow: hidden; }
.mini-bar > div { height: 100%; border-radius: 99px; transition: width .3s ease; }

/* Quick Prompt Runner */
.runner { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.runner input {
  flex: 1; min-width: 240px; background: rgba(0,0,0,0.35); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 12px; color: var(--text); font-family: var(--sans); font-size: 13px;
}
.runner input:focus { outline: none; border-color: var(--amber); }
.runner-out {
  margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: rgba(0,0,0,0.35);
  border: 1px solid var(--border); font-family: var(--mono); font-size: 12px; color: #cbd5e1;
  max-height: 110px; overflow: auto; white-space: pre-wrap; display: none;
}

/* Requests Table */
.tbl-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 11.5px; font-variant-numeric: tabular-nums; }
th {
  text-align: left; padding: 7px 10px; color: var(--muted); font-size: 10px;
  letter-spacing: 0.08em; text-transform: uppercase; border-bottom: 1px solid var(--border);
}
td { padding: 8px 10px; border-bottom: 1px solid rgba(255,255,255,0.04); color: var(--text); }
tr:hover td { background: rgba(255,255,255,0.025); }
.num { text-align: right; }
.c-hi-cyan { color: var(--cyan); font-weight: 600; }
.c-hi-amber { color: var(--amber); font-weight: 600; }
.c-hi-violet { color: var(--violet); font-weight: 600; }
.c-hi-emerald { color: var(--emerald); font-weight: 600; }
</style>
</head>
<body>
<div class="wrap">

  <!-- Header -->
  <div class="topbar">
    <div class="brand">
      <div class="orb"></div>
      <div>
        <div class="brand-title"><span>RADIANCE</span> // distributed-llama</div>
        <div class="brand-sub" id="modelSub">Connecting to inference cluster...</div>
      </div>
    </div>
    <div class="pills">
      <span class="pill state-idle" id="statePill"><span class="dot"></span><span id="stateText">IDLE</span></span>
      <span class="pill accent-amber" id="topoPill">--</span>
      <span class="pill accent-cyan" id="fabricPill">--</span>
      <span class="pill accent-violet" id="mtpPill">--</span>
      <span class="pill" id="uptimePill">UP 00:00:00</span>
    </div>
    <div class="actions">
      <button class="btn active" id="pauseBtn" type="button">● LIVE 4Hz</button>
      <a class="btn" href="/" id="chatLink" style="display:none">Chat UI</a>
      <a class="btn" href="/metrics" target="_blank">/metrics</a>
    </div>
  </div>

  <!-- 5 Hero KPIs -->
  <div class="kpis">
    <div class="card c-cyan">
      <div class="kpi-label"><span>Decode Speed</span><span id="peakBadge">PEAK --</span></div>
      <div class="kpi-val" id="decodeTps">0.0<span class="unit">tok/s</span></div>
      <div class="kpi-sub"><span>TPOT <b id="tpotMs">-- ms</b></span><span>Last <b id="decodeEma">--</b></span></div>
      <div class="bar-track"><div class="bar-fill" id="decodeBar" style="width:0%;background:linear-gradient(90deg,#0891b2,#22d3ee)"></div></div>
    </div>

    <div class="card c-amber">
      <div class="kpi-label"><span>Prefill / TTFT</span><span id="reqCountBadge">0 REQS</span></div>
      <div class="kpi-val" id="prefillTps">0.0<span class="unit">tok/s</span></div>
      <div class="kpi-sub"><span>TTFT <b id="ttftMs">-- ms</b></span><span>Gen <b id="totalGenTok">0</b></span></div>
      <div class="bar-track"><div class="bar-fill" id="prefillBar" style="width:0%;background:linear-gradient(90deg,#d97706,#f59e0b)"></div></div>
    </div>

    <div class="card c-violet">
      <div class="kpi-label"><span>MTP Speculation</span><span id="draftStepBadge">DRAFT -- ms</span></div>
      <div class="kpi-val" id="tokPerFwd">1.00<span class="unit">tok/fwd</span></div>
      <div class="kpi-sub"><span>Accept <b id="acceptPct">0.0%</b></span><span id="acceptFrac">0/0</span></div>
      <div class="bar-track"><div class="bar-fill" id="acceptBar" style="width:0%;background:linear-gradient(90deg,#7c3aed,#a78bfa)"></div></div>
    </div>

    <div class="card c-emerald">
      <div class="kpi-label"><span>Context / KV Cache</span><span id="cacheHitsBadge">0 HITS</span></div>
      <div class="kv-row">
        <div>
          <div class="kpi-val" style="font-size:22px" id="ctxPos">0<span class="unit" id="ctxMax">/ 0k</span></div>
          <div class="kpi-sub" style="margin-top:6px"><span>Saved <b id="cachedTok">0</b> tok</span></div>
        </div>
        <div class="ring-wrap">
          <svg viewBox="0 0 60 60">
            <circle cx="30" cy="30" r="24" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="5"/>
            <circle id="kvRing" cx="30" cy="30" r="24" fill="none" stroke="#10b981" stroke-width="5"
              stroke-linecap="round" stroke-dasharray="150.8" stroke-dashoffset="150.8"/>
          </svg>
          <div class="ring-pct" id="kvPct">0%</div>
        </div>
      </div>
    </div>

    <div class="card c-rose">
      <div class="kpi-label"><span>10 GbE Fabric</span><span id="syncAvgBadge">SYNC -- ms</span></div>
      <div class="kpi-val" id="netMbs">0.0<span class="unit">MB/s</span></div>
      <div class="kpi-sub"><span>Per fwd <b id="kbPerFwd">0 KB</b></span><span>Compute <b id="compAvgMs">-- ms</b></span></div>
      <div class="bar-track"><div class="bar-fill" id="netBar" style="width:0%;background:linear-gradient(90deg,#e11d48,#fb7185)"></div></div>
    </div>
  </div>

  <!-- Live Canvas Charts -->
  <div class="grid-2">
    <div class="card c-cyan">
      <div class="panel-hdr">
        <div class="panel-title">Live Throughput &amp; Cluster CPU (60s Rolling)</div>
        <div class="legend">
          <span class="leg-item"><span class="leg-sw" style="background:var(--cyan)"></span>Decode tok/s</span>
          <span class="leg-item"><span class="leg-sw" style="background:var(--emerald)"></span>Cluster CPU %</span>
        </div>
      </div>
      <div class="chart-box"><canvas id="tpsChart"></canvas></div>
    </div>

    <div class="card c-amber">
      <div class="panel-hdr">
        <div class="panel-title">Forward Latency Breakdown (ms / forward)</div>
        <div class="legend">
          <span class="leg-item"><span class="leg-sw" style="background:var(--amber)"></span>Compute</span>
          <span class="leg-item"><span class="leg-sw" style="background:var(--cyan)"></span>Sync</span>
          <span class="leg-item"><span class="leg-sw" style="background:var(--emerald)"></span>Draft</span>
        </div>
      </div>
      <div class="chart-box"><canvas id="latChart"></canvas></div>
    </div>
  </div>

  <!-- Histogram & Cluster Nodes -->
  <div class="grid-2">
    <div class="card c-violet">
      <div class="panel-hdr">
        <div class="panel-title">MTP Verification Batch Histogram</div>
        <div class="legend" id="histSummary">0 total forwards</div>
      </div>
      <div class="hist-list" id="histList">
        <div style="color:var(--muted);font-family:var(--mono);font-size:12px">Waiting for forwards...</div>
      </div>
    </div>

    <div class="card c-emerald">
      <div class="panel-hdr">
        <div class="panel-title">Cluster Hardware Telemetry</div>
        <div class="legend" id="clusterLegend">Polling host telemetry...</div>
      </div>
      <div class="nodes-grid" id="nodesGrid"></div>
    </div>
  </div>

  <!-- Quick Test Runner -->
  <div class="card c-amber">
    <div class="panel-hdr">
      <div class="panel-title">Live Telemetry Probe (Stream a Prompt Directly)</div>
      <div class="actions">
        <button class="btn" type="button" onclick="setPrompt('Explain how a CPU cache works and why it matters for performance.')">Explain Cache</button>
        <button class="btn" type="button" onclick="setPrompt('Write a clean Python function that merges two sorted linked lists with type hints and edge-case tests.')">Python Code</button>
        <button class="btn" type="button" onclick="setPrompt('List 5 quick facts about 10GbE networking.')">Short Ping</button>
      </div>
    </div>
    <form class="runner" id="runForm">
      <input id="runInput" placeholder="Type a prompt to watch live decode tok/s, latency breakdown, and cluster telemetry..." />
      <button class="btn active" id="runBtn" type="submit">Run Probe</button>
    </form>
    <div class="runner-out" id="runOut"></div>
  </div>

  <!-- Recent Requests -->
  <div class="card">
    <div class="panel-hdr">
      <div class="panel-title">Recent Completions</div>
      <div class="legend" id="totalsLegend">0 prompt · 0 generated tokens</div>
    </div>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th><th>Time</th>
            <th class="num">Prompt</th><th class="num">Cached</th><th class="num">Output</th>
            <th class="num">TTFT</th><th class="num">Prefill</th><th class="num">Decode</th>
            <th class="num">Accept</th><th class="num">Tok/Fwd</th>
          </tr>
        </thead>
        <tbody id="reqBody">
          <tr><td colspan="10" style="color:var(--muted);text-align:center;padding:14px">No requests completed yet</td></tr>
        </tbody>
      </table>
    </div>
  </div>

</div>

<script>
const $ = id => document.getElementById(id);
let live = true, lastData = null, clusterData = null;
const liveWave = Array.from({length: 120}, () => ({tps: 0, cpu: 0}));

if (location.pathname === '/dashboard') $('chatLink').style.display = 'inline-flex';
$('pauseBtn').onclick = () => {
  live = !live;
  $('pauseBtn').textContent = live ? '● LIVE 4Hz' : '❚❚ PAUSED';
  $('pauseBtn').classList.toggle('active', live);
};
function setPrompt(s) { $('runInput').value = s; $('runInput').focus(); }
function fmtInt(n) { return (n || 0).toLocaleString(); }
function fmtUptime(s) {
  s = Math.max(0, Math.floor(s || 0));
  const h = String(Math.floor(s / 3600)).padStart(2, '0');
  const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const sec = String(s % 60).padStart(2, '0');
  return 'UP ' + h + ':' + m + ':' + sec;
}

function drawChart(canvasId, seriesList, opts) {
  const c = $(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (!w || !h) return;
  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 40, r: 10, t: 10, b: 20 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  let maxY = opts.minMaxY || 10;
  if (opts.stacked) {
    const n = seriesList[0].vals.length;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (const ser of seriesList) s += (ser.vals[i] || 0);
      if (s > maxY) maxY = s;
    }
  } else {
    for (const ser of seriesList) {
      if (ser.fixedMax) continue;
      for (const v of ser.vals) if (v > maxY) maxY = v;
    }
  }
  maxY = Math.ceil(maxY * 1.15);

  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.fillStyle = '#64748b';
  ctx.font = '10px ui-monospace, monospace';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + ph * (1 - g / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const label = Math.round(maxY * g / 4);
    ctx.fillText(label + (opts.unit || ''), 4, y + 3);
  }

  const n = seriesList[0].vals.length;
  if (n < 2) {
    ctx.fillStyle = '#4c5870';
    ctx.font = '12px ui-monospace, monospace';
    ctx.fillText('Streaming telemetry will appear as tokens generate...', pad.l + 12, pad.t + ph / 2);
    return;
  }

  const xAt = i => pad.l + (i / Math.max(1, n - 1)) * pw;

  if (opts.stacked) {
    let base = new Array(n).fill(0);
    for (const ser of seriesList) {
      const top = base.map((b, i) => b + (ser.vals[i] || 0));
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xAt(i), y = pad.t + ph * (1 - top[i] / maxY);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      for (let i = n - 1; i >= 0; i--) {
        const x = xAt(i), y = pad.t + ph * (1 - base[i] / maxY);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = ser.fill;
      ctx.fill();

      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xAt(i), y = pad.t + ph * (1 - top[i] / maxY);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.strokeStyle = ser.color;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      base = top;
    }
  } else {
    for (const ser of seriesList) {
      const ym = ser.fixedMax || maxY;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xAt(i), y = pad.t + ph * (1 - Math.min(ym, ser.vals[i] || 0) / ym);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.strokeStyle = ser.color;
      ctx.lineWidth = 2;
      ctx.shadowColor = ser.color;
      ctx.shadowBlur = ser.glow ? 8 : 0;
      ctx.stroke();
      ctx.shadowBlur = 0;

      if (ser.fill) {
        ctx.lineTo(xAt(n - 1), pad.t + ph);
        ctx.lineTo(xAt(0), pad.t + ph);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        grad.addColorStop(0, ser.fill);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = grad;
        ctx.fill();
      }
    }
  }
}

function render(d) {
  lastData = d;
  const m = d.model || {}, c = d.cluster || {}, l = d.live || {}, t = d.totals || {}, mtp = d.mtp || {}, ctx = d.context || {};

  $('modelSub').textContent = `${m.name || 'Model'} (${m.arch || ''}) · ${m.layers || 0}L · dim ${m.dim || 0}` +
    (m.experts ? ` · MoE ${m.activeExperts}/${m.experts}` : '') + ` · ${m.weightType || ''}/${m.syncType || ''}`;
  const st = (l.state || 'idle').toLowerCase();
  const sp = $('statePill');
  sp.className = 'pill state-' + st;
  $('stateText').textContent = st.toUpperCase();
  $('topoPill').textContent = `${c.nNodes || 1}N · ${c.nThreads || 1}t/node` + (c.pairedReduce ? ` · ${c.nHosts}×2 NUMA-0` : '');
  $('fabricPill').textContent = (c.pairedReduce ? 'PAIRED REDUCE 4×' : 'FLAT SYNC') + ' · ' + (c.logitsMode || 'FULL');
  $('mtpPill').textContent = mtp.maxDraft > 0 ? `MTP d${mtp.maxDraft} · m=${(mtp.margin || 1.5).toFixed(1)}` : 'MTP OFF';
  $('uptimePill').textContent = fmtUptime(d.uptimeSec);

  const tps = l.decodeTps || 0;
  const lastTps = l.lastDecodeTps || l.decodeEmaTps || 0;
  $('decodeTps').innerHTML = tps.toFixed(1) + '<span class="unit">tok/s</span>';
  $('decodeTps').style.color = st === 'idle' ? '#64748b' : '#fff';
  $('peakBadge').textContent = 'PEAK ' + (t.peakDecodeTps || 0).toFixed(1);
  $('tpotMs').textContent = tps > 0.1 ? (1000 / tps).toFixed(1) + ' ms' : (lastTps > 0.1 ? (1000 / lastTps).toFixed(1) + ' ms' : '-- ms');
  $('decodeEma').textContent = lastTps > 0.1 ? lastTps.toFixed(1) + ' t/s' : '--';
  $('decodeBar').style.width = Math.min(100, (tps / Math.max(120, t.peakDecodeTps || 120)) * 100) + '%';

  const ptps = l.prefillTps || 0;
  $('prefillTps').innerHTML = ptps.toFixed(1) + '<span class="unit">tok/s</span>';
  $('reqCountBadge').textContent = fmtInt(t.requests) + ' REQS';
  $('ttftMs').textContent = l.ttftMs > 0 ? l.ttftMs.toFixed(0) + ' ms' : '-- ms';
  $('totalGenTok').textContent = fmtInt(t.genTokens);
  $('prefillBar').style.width = Math.min(100, (ptps / 220) * 100) + '%';

  $('tokPerFwd').innerHTML = (mtp.tokPerFwd || 1).toFixed(2) + '<span class="unit">tok/fwd</span>';
  $('acceptPct').textContent = (mtp.acceptPct || 0).toFixed(1) + '%';
  $('acceptFrac').textContent = fmtInt(mtp.accepted) + '/' + fmtInt(mtp.drafted);
  $('draftStepBadge').textContent = 'DRAFT ' + (mtp.avgDraftStepMs || 0).toFixed(2) + ' ms';
  $('acceptBar').style.width = Math.min(100, mtp.acceptPct || 0) + '%';

  const pos = ctx.pos || 0, maxSeq = ctx.maxSeqLen || 1;
  const pct = Math.min(100, (pos / maxSeq) * 100);
  $('ctxPos').innerHTML = fmtInt(pos) + `<span class="unit">/ ${Math.round(maxSeq / 1000)}k</span>`;
  $('cacheHitsBadge').textContent = fmtInt(ctx.cacheHits) + ' HITS';
  $('cachedTok').textContent = fmtInt(ctx.cachedTokens);
  $('kvPct').textContent = pct < 1 && pct > 0 ? pct.toFixed(1) + '%' : Math.round(pct) + '%';
  $('kvRing').setAttribute('stroke-dashoffset', (150.8 * (1 - pct / 100)).toFixed(1));

  let avgCpu = (d.host && d.host.cpuPct) ? d.host.cpuPct : 0;
  let hostNetMBs = (d.host ? ((d.host.netTxMBs || 0) + (d.host.netRxMBs || 0)) : 0);
  if (clusterData && clusterData.hosts && clusterData.hosts.length) {
    avgCpu = clusterData.hosts.reduce((a, h) => a + (h.cpuPct || 0), 0) / clusterData.hosts.length;
    hostNetMBs = clusterData.hosts.reduce((a, h) => a + (h.netTxMBs || 0) + (h.netRxMBs || 0), 0);
  }
  const netMBs = st === 'idle' ? hostNetMBs : Math.max(l.netMBs || 0, hostNetMBs);
  $('netMbs').innerHTML = netMBs.toFixed(1) + '<span class="unit">MB/s</span>';
  $('kbPerFwd').textContent = (l.netKbPerFwd || 0).toFixed(0) + ' KB';
  $('syncAvgBadge').textContent = 'SYNC ' + (l.avgSyncMs || 0).toFixed(1) + ' ms';
  $('compAvgMs').textContent = (l.avgComputeMs || 0).toFixed(1) + ' ms';
  $('netBar').style.width = Math.min(100, (netMBs / 1200) * 100) + '%';

  liveWave.push({ tps: tps, cpu: avgCpu });
  if (liveWave.length > 120) liveWave.shift();
  const hist = d.series || [];
  drawChart('tpsChart', [
    { vals: liveWave.map(p => p.tps), color: '#22d3ee', fill: 'rgba(34,211,238,0.22)', glow: true },
    { vals: liveWave.map(p => p.cpu), color: '#10b981', fixedMax: 100 }
  ], { minMaxY: 80, unit: '' });

  drawChart('latChart', [
    { vals: hist.map(p => p.comp), color: '#f59e0b', fill: 'rgba(245,158,11,0.30)' },
    { vals: hist.map(p => p.sync), color: '#22d3ee', fill: 'rgba(34,211,238,0.28)' },
    { vals: hist.map(p => p.draft), color: '#10b981', fill: 'rgba(16,185,129,0.28)' }
  ], { stacked: true, minMaxY: 40, unit: 'ms' });

  const rows = mtp.rows || [];
  let maxCnt = 1, totFwd = 0;
  for (const r of rows) { if (r.count > maxCnt) maxCnt = r.count; totFwd += r.count; }
  $('histSummary').textContent = fmtInt(totFwd) + ' total forwards';
  if (totFwd > 0) {
    $('histList').innerHTML = rows.filter(r => r.count > 0).map(r => {
      const share = ((r.count / totFwd) * 100).toFixed(0);
      const w = Math.max(2, (r.count / maxCnt) * 100).toFixed(1);
      return `<div class="hist-row">
        <div>${r.rows} row${r.rows > 1 ? 's' : ''}</div>
        <div class="hist-track"><div class="hist-fill" style="width:${w}%"></div></div>
        <div class="hist-meta"><b>${r.avgMs.toFixed(1)} ms</b> · ${r.count} (${share}%)</div>
      </div>`;
    }).join('');
  }

  renderNodes(d.host);

  $('totalsLegend').textContent = `${fmtInt(t.promptTokens)} prompt · ${fmtInt(t.genTokens)} generated tokens`;
  const reqs = d.recent || [];
  if (reqs.length > 0) {
    $('reqBody').innerHTML = reqs.slice().reverse().map(r => `<tr>
      <td>#${r.id}</td>
      <td>${r.time}</td>
      <td class="num">${fmtInt(r.prompt)}</td>
      <td class="num c-hi-emerald">${fmtInt(r.cached)}</td>
      <td class="num">${fmtInt(r.output)}</td>
      <td class="num">${r.ttftMs.toFixed(0)} ms</td>
      <td class="num c-hi-amber">${r.prefillTps.toFixed(1)} t/s</td>
      <td class="num c-hi-cyan">${r.decodeTps.toFixed(1)} t/s</td>
      <td class="num c-hi-violet">${r.acceptPct.toFixed(1)}%</td>
      <td class="num">${r.tokPerFwd.toFixed(2)}×</td>
    </tr>`).join('');
  }
}

function renderNodes(rootHost) {
  const nodes = (clusterData && clusterData.hosts && clusterData.hosts.length)
    ? clusterData.hosts
    : (rootHost ? [rootHost] : []);
  if (!nodes.length) return;
  $('clusterLegend').textContent = clusterData && clusterData.hosts
    ? `${nodes.length} physical hosts · ${nodes.length * 2} NUMA sockets`
    : 'Root host (open via :8081/dashboard for all 4 hosts)';
  $('nodesGrid').innerHTML = nodes.map((h, idx) => {
    const cpu = Math.min(100, Math.max(0, h.cpuPct || 0));
    const ramPct = h.ramTotalGb > 0 ? Math.min(100, (h.ramUsedGb / h.ramTotalGb) * 100) : 0;
    const cpuCol = cpu > 80 ? '#f59e0b' : (cpu > 30 ? '#22d3ee' : '#10b981');
    return `<div class="node-card">
      <div class="node-hdr">
        <div class="node-name"><span class="dot" style="color:#10b981"></span>${h.name}</div>
        <span class="node-role">${idx === 0 ? 'ROOT · NUMA-0+1' : 'WORKER · NUMA-0+1'}</span>
      </div>
      <div class="node-stat"><span>CPU</span><b>${cpu.toFixed(0)}%</b></div>
      <div class="mini-bar"><div style="width:${cpu}%;background:${cpuCol}"></div></div>
      <div class="node-stat"><span>RAM</span><b>${(h.ramUsedGb||0).toFixed(1)} / ${(h.ramTotalGb||0).toFixed(0)} GB</b></div>
      <div class="mini-bar"><div style="width:${ramPct}%;background:#a78bfa"></div></div>
      <div class="node-stat"><span>10GbE TX / RX</span><b>${(h.netTxMBs||0).toFixed(1)} / ${(h.netRxMBs||0).toFixed(1)} MB/s</b></div>
    </div>`;
  }).join('');
}

async function pollMetrics() {
  if (live) {
    try {
      const r = await fetch('/api/metrics', { cache: 'no-store' });
      if (r.ok) render(await r.json());
    } catch (e) {}
  }
  setTimeout(pollMetrics, 250);
}

async function pollCluster() {
  if (live) {
    try {
      const r = await fetch('/api/cluster', { cache: 'no-store' });
      if (r.ok) { clusterData = await r.json(); if (lastData) renderNodes(lastData.host); }
    } catch (e) {}
  }
  setTimeout(pollCluster, 1800);
}

$('runForm').onsubmit = async e => {
  e.preventDefault();
  const q = $('runInput').value.trim();
  if (!q || $('runBtn').disabled) return;
  $('runBtn').disabled = true;
  $('runBtn').textContent = 'Running...';
  const out = $('runOut');
  out.style.display = 'block';
  out.textContent = '';
  try {
    const r = await fetch('/v1/chat/completions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: q }], stream: true, max_tokens: 256 })
    });
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line.startsWith('data:')) continue;
        const p = line.slice(5).trim();
        if (p === '[DONE]') continue;
        try {
          const delta = JSON.parse(p).choices[0].delta.content;
          if (delta) { out.textContent += delta; out.scrollTop = out.scrollHeight; }
        } catch (x) {}
      }
    }
  } catch (err) {
    out.textContent += '\n[error: ' + err.message + ']';
  }
  $('runBtn').disabled = false;
  $('runBtn').textContent = 'Run Probe';
};

pollMetrics();
pollCluster();
</script>
</body>
</html>
)RADIANCE_HTML";
