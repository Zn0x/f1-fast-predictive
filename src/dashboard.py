"""Dashboard web post-tanda liviano (HTML/CSS/SVG puro, 100% offline) servido por FastAPI."""

from __future__ import annotations


def render_dashboard_html() -> str:
    return """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>F1 / LMU Telemetry Dashboard</title>
  <style>
    :root {
      --bg: #0b0f17;
      --card: #131a26;
      --border: #243044;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #ef4444;
      --blue: #38bdf8;
      --green: #22c55e;
      --yellow: #facc15;
      --purple: #a855f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px;
    }
    .container { max-width: 1280px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.4px; }
    .subtitle { color: var(--muted); font-size: 0.85rem; margin-top: 2px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    select, button, a.btn {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 12px; font-size: 0.85rem; cursor: pointer;
      text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
    }
    button:hover, a.btn:hover, select:hover { border-color: var(--blue); }
    a.btn-csv { border-color: #16a34a; color: #86efac; }
    a.btn-xlsx { border-color: #2563eb; color: #93c5fd; }
    .kpis {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px; margin-bottom: 16px;
    }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 14px;
    }
    .kpi-label { color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.6px; }
    .kpi-val { font-family: Consolas, monospace; font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
    .kpi-sub { color: var(--muted); font-size: 0.78rem; margin-top: 2px; }
    .grid-2 {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 14px; margin-bottom: 16px;
    }
    h2 { margin: 0 0 10px 0; font-size: 0.98rem; color: #cbd5e1; }
    .chart-box { width: 100%; height: 230px; }
    .sector-row {
      display: grid; grid-template-columns: 44px 85px 1fr 75px;
      align-items: center; gap: 10px; margin: 10px 0; font-family: Consolas, monospace; font-size: 0.86rem;
    }
    .bar-bg { background: #1e293b; border-radius: 6px; height: 14px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 6px; transition: width 0.25s; }
    .setup-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px; margin-bottom: 10px;
    }
    .setup-tile {
      background: #0f1623; border: 1.5px solid var(--border); border-radius: 8px; padding: 10px;
    }
    .setup-tile.ok { border-color: var(--green); }
    .setup-tile.warn { border-color: var(--yellow); }
    .setup-tile.alert { border-color: var(--accent); }
    .setup-title { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }
    .setup-val { font-family: Consolas, monospace; font-size: 1.05rem; font-weight: 700; margin-top: 4px; }
    .advice-list { margin: 8px 0 0 0; padding-left: 18px; color: #cbd5e1; font-size: 0.85rem; line-height: 1.45; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-family: Consolas, monospace; }
    th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: right; }
    th:first-child, td:first-child { text-align: left; }
    th { color: var(--muted); font-family: "Segoe UI", sans-serif; font-weight: 600; }
    .tag { padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; }
    .tag-ok { background: rgba(34,197,94,0.18); color: #86efac; }
    .tag-warn { background: rgba(250,204,21,0.18); color: #fde047; }
    .empty { color: var(--muted); text-align: center; padding: 36px 12px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>F1 / LMU Predictive Telemetry Dashboard</h1>
        <div class="subtitle">Análisis post-tanda sobre SQLite (data/telemetry.db) · Exportación lista para SQL, Power BI y Looker Studio</div>
      </div>
      <div class="controls">
        <select id="sessionSelect" title="Filtrar por sesión"></select>
        <select id="modeSelect" title="Modo de Setup">
          <option value="RACE">Setup: CARRERA</option>
          <option value="QUALY">Setup: QUALY</option>
          <option value="PRACTICE">Setup: PRÁCTICA</option>
        </select>
        <button id="refreshBtn" type="button">Actualizar</button>
        <a id="csvLink" class="btn btn-csv" href="/export/csv">Descargar CSV</a>
        <a id="xlsxLink" class="btn btn-xlsx" href="/export/xlsx">Descargar Excel (.xlsx)</a>
      </div>
    </header>

    <div class="kpis" id="kpiRow"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Evolución de Tiempos de Vuelta (s)</h2>
        <div id="lapChart" class="chart-box"></div>
      </div>
      <div class="card">
        <h2>Delta por Sector (Última vuelta vs Mejor histórico)</h2>
        <div id="sectorBox"></div>
        <div id="sectorFocus" class="kpi-sub" style="margin-top:12px;"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Desgaste de Neumáticos por Vuelta (% vida restante)</h2>
        <div id="wearChart" class="chart-box"></div>
      </div>
      <div class="card">
        <h2>Setup Recomendado (Electrónica &amp; Aerodinámica)</h2>
        <div id="setupCards" class="setup-grid"></div>
        <ul id="setupReasons" class="advice-list"></ul>
      </div>
    </div>

    <div class="card" style="margin-bottom:16px;">
      <h2>Análisis por Curva / Mini-Sector (Delta vs Rival y Velocidad Mínima en Vértice)</h2>
      <div id="minisectorBox"></div>
    </div>

    <div class="card">
      <h2>Detalle de Vueltas Registradas</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Vuelta</th>
              <th>Tiempo</th>
              <th>S1</th>
              <th>S2</th>
              <th>S3</th>
              <th>Fuel (L)</th>
              <th>FL / FR (%)</th>
              <th>RL / RR (%)</th>
              <th>Coasting</th>
              <th>Freno Máx</th>
              <th>Estado</th>
            </tr>
          </thead>
          <tbody id="lapsTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const fmt = (v, d = 3) => (v === null || v === undefined ? "--" : Number(v).toFixed(d));

    function renderLineChart(containerId, seriesList, yUnit = "", invertY = false) {
      const el = document.getElementById(containerId);
      const allPts = seriesList.flatMap(s => s.points).filter(p => p.y !== null && p.y !== undefined);
      if (!allPts.length) {
        el.innerHTML = '<div class="empty">Sin datos suficientes para graficar todavía.</div>';
        return;
      }
      const w = 540, h = 220, padL = 48, padR = 16, padT = 16, padB = 28;
      const xs = allPts.map(p => p.x);
      const ys = allPts.map(p => p.y);
      const minX = Math.min(...xs), maxX = Math.max(...xs) || minX + 1;
      const rawMinY = Math.min(...ys), rawMaxY = Math.max(...ys);
      const spanY = Math.max(0.5, rawMaxY - rawMinY);
      const minY = rawMinY - spanY * 0.1, maxY = rawMaxY + spanY * 0.1;

      const sx = x => padL + ((x - minX) / Math.max(1, maxX - minX)) * (w - padL - padR);
      const sy = y => {
        const norm = (y - minY) / Math.max(0.001, maxY - minY);
        return invertY ? padT + norm * (h - padT - padB) : h - padB - norm * (h - padT - padB);
      };

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const val = minY + (i / 4) * (maxY - minY);
        const yPos = sy(val);
        grid += `<line x1="${padL}" y1="${yPos}" x2="${w - padR}" y2="${yPos}" stroke="#1e293b" stroke-width="1"/>`;
        grid += `<text x="${padL - 6}" y="${yPos + 4}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="Consolas">${val.toFixed(1)}${yUnit}</text>`;
      }

      let paths = "";
      let legend = "";
      seriesList.forEach((s, idx) => {
        const valid = s.points.filter(p => p.y !== null && p.y !== undefined);
        if (!valid.length) return;
        const d = valid.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;
        valid.forEach(p => {
          paths += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.6" fill="${s.color}"/>`;
        });
        legend += `<rect x="${padL + idx * 82}" y="4" width="10" height="4" fill="${s.color}"/>` +
                  `<text x="${padL + idx * 82 + 14}" y="9" fill="#cbd5e1" font-size="10">${s.name}</text>`;
      });

      el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="100%">${grid}${paths}${legend}</svg>`;
    }

    async function loadDashboard() {
      const sel = document.getElementById("sessionSelect");
      const mode = document.getElementById("modeSelect").value;
      const sessionId = sel.value || "";

      const params = new URLSearchParams({ session_mode: mode });
      if (sessionId) params.set("session_id", sessionId);

      const resp = await fetch(`/dashboard/data?${params.toString()}`);
      const data = await resp.json();

      // Poblar selector de sesiones si estaba vacío o cambió el conteo
      if (sel.options.length !== data.sessions.length + 1) {
        const prev = sel.value;
        sel.innerHTML = '<option value="">Última sesión activa</option>';
        data.sessions.forEach(s => {
          const opt = document.createElement("option");
          opt.value = s.session_id;
          opt.textContent = `#${s.session_id} · ${s.track_name} · ${s.car_name} (${s.valid_laps}v)`;
          sel.appendChild(opt);
        });
        if (prev) sel.value = prev;
      }

      // Actualizar links de descarga con filtro de sesión si aplica
      const expQuery = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
      document.getElementById("csvLink").href = `/export/csv${expQuery}`;
      document.getElementById("xlsxLink").href = `/export/xlsx${expQuery}`;

      const sd = data.sector_deltas || {};
      const setup = data.setup_advice || {};
      const laps = data.laps || [];

      document.getElementById("kpiRow").innerHTML = `
        <div class="card"><div class="kpi-label">Circuito / Auto</div><div class="kpi-val" style="font-size:1.05rem;">${data.selected_track || "--"}</div><div class="kpi-sub">${data.selected_car || "--"}</div></div>
        <div class="card"><div class="kpi-label">Mejor Vuelta (PB)</div><div class="kpi-val" style="color:var(--green)">${fmt(sd.pb_lap_s)}s</div><div class="kpi-sub">${sd.total_valid_laps || 0} vueltas válidas</div></div>
        <div class="card"><div class="kpi-label">Vuelta Teórica</div><div class="kpi-val" style="color:var(--blue)">${fmt(sd.theoretical_best_s)}s</div><div class="kpi-sub">Ganancia potencial: ${fmt(sd.potential_gain_s)}s</div></div>
        <div class="card"><div class="kpi-label">Consumo Promedio</div><div class="kpi-val">${fmt(setup.metrics?.fuel_used_per_lap_l, 2)} L/v</div><div class="kpi-sub">Perfil Aero: ${(setup.aero_profile || "--").toUpperCase()}</div></div>
        <div class="card"><div class="kpi-label">Peor Sector</div><div class="kpi-val" style="color:var(--yellow)">${sd.worst_sector || "--"}</div><div class="kpi-sub">${sd.worst_sector_loss_s !== null && sd.worst_sector_loss_s !== undefined ? "+" + fmt(sd.worst_sector_loss_s) + "s" : "--"}</div></div>
      `;

      // Gráfico de tiempos de vuelta
      const cleanLaps = laps.filter(l => l.is_valid && !l.is_in_lap && !l.is_out_lap && !l.is_fcy_sc);
      renderLineChart("lapChart", [
        { name: "Vuelta (s)", color: "#38bdf8", points: cleanLaps.map(l => ({ x: l.lap_number, y: l.lap_time_s })) }
      ], "s");

      // Barras de delta por sector
      const deltas = sd.sector_deltas_s || {};
      const bests = { S1: sd.best_s1_s, S2: sd.best_s2_s, S3: sd.best_s3_s };
      const maxLoss = Math.max(0.5, ...Object.values(deltas).filter(v => v !== null && v !== undefined).map(Math.abs));
      document.getElementById("sectorBox").innerHTML = ["S1", "S2", "S3"].map(sec => {
        const d = deltas[sec];
        const pct = d !== null && d !== undefined ? Math.min(100, (Math.abs(d) / maxLoss) * 100) : 0;
        const color = d === null || d === undefined ? "#475569" : (d <= 0.05 ? "var(--green)" : (d <= 0.25 ? "var(--yellow)" : "var(--accent)"));
        return `
          <div class="sector-row">
            <strong>${sec}</strong>
            <span style="color:var(--muted)">Best ${fmt(bests[sec])}s</span>
            <div class="bar-bg"><div class="bar-fill" style="width:${pct}%; background:${color};"></div></div>
            <span style="color:${color}; text-align:right;">${d !== null && d !== undefined ? (d >= 0 ? "+" : "") + fmt(d) + "s" : "--"}</span>
          </div>`;
      }).join("");
      document.getElementById("sectorFocus").textContent = setup.sector_focus || "Completá vueltas con sectores S1/S2/S3 para ver el foco de mejora.";

      // Gráfico desgaste 4 ruedas
      renderLineChart("wearChart", [
        { name: "FL", color: "#38bdf8", points: laps.map(l => ({ x: l.lap_number, y: l.fl_wear_pct })) },
        { name: "FR", color: "#22c55e", points: laps.map(l => ({ x: l.lap_number, y: l.fr_wear_pct })) },
        { name: "RL", color: "#facc15", points: laps.map(l => ({ x: l.lap_number, y: l.rl_wear_pct })) },
        { name: "RR", color: "#ef4444", points: laps.map(l => ({ x: l.lap_number, y: l.rr_wear_pct })) },
      ], "%");

      // Tarjetas de Setup
      const cards = setup.overlay_cards || {};
      document.getElementById("setupCards").innerHTML = ["TC", "ABS_BB", "MAP", "WING"].map(k => {
        const c = cards[k] || { label: k, value: "--", level: "ok" };
        return `<div class="setup-tile ${c.level || "ok"}"><div class="setup-title">${c.label}</div><div class="setup-val">${c.value}</div></div>`;
      }).join("");

      const reasons = [...(setup.electronics || []), ...(setup.aerodynamics || [])]
        .map(item => `<li><strong>${item.parameter}:</strong> ${item.action} — <span style="color:var(--muted)">${item.reason}</span></li>`)
        .join("");
      document.getElementById("setupReasons").innerHTML = reasons || "<li>Sin datos de telemetría todavía.</li>";

      // Mini-sectores / curvas vs rival
      const msList = data.minisector_summary?.minisectors || [];
      const msBox = document.getElementById("minisectorBox");
      if (!msList.length) {
        msBox.innerHTML = '<div class="empty">Todavía no hay mini-sectores registrados (se graban automáticamente en LMU al completar vueltas).</div>';
      } else {
        const maxMs = Math.max(0.3, ...msList.map(m => Math.abs(m.avg_delta_vs_rival_s ?? m.avg_delta_vs_pb_s ?? 0)));
        msBox.innerHTML = msList.map(m => {
          const d = m.avg_delta_vs_rival_s !== null && m.avg_delta_vs_rival_s !== undefined ? m.avg_delta_vs_rival_s : m.avg_delta_vs_pb_s;
          const pct = d !== null && d !== undefined ? Math.min(100, (Math.abs(d) / maxMs) * 100) : 0;
          const color = d === null || d === undefined ? "#475569" : (d <= 0 ? "var(--green)" : (d <= 0.12 ? "var(--yellow)" : "var(--accent)"));
          const vminTxt = m.avg_player_vmin_kmh !== null ? `${fmt(m.avg_player_vmin_kmh, 0)} km/h` : "--";
          const rVminTxt = m.avg_rival_vmin_kmh !== null ? ` vs ${fmt(m.avg_rival_vmin_kmh, 0)}` : "";
          return `
            <div class="sector-row" style="grid-template-columns: 78px 140px 1fr 85px;">
              <strong>Tramo ${m.minisector_idx}</strong>
              <span style="color:var(--muted)">Vmin ${vminTxt}${rVminTxt}</span>
              <div class="bar-bg"><div class="bar-fill" style="width:${pct}%; background:${color};"></div></div>
              <span style="color:${color}; text-align:right;">${d !== null && d !== undefined ? (d >= 0 ? "+" : "") + fmt(d) + "s" : "--"}</span>
            </div>`;
        }).join("");
      }

      // Tabla de vueltas
      const tbody = document.getElementById("lapsTableBody");
      if (!laps.length) {
        tbody.innerHTML = '<tr><td colspan="9" class="empty">Todavía no hay vueltas registradas en data/telemetry.db.</td></tr>';
      } else {
        tbody.innerHTML = laps.slice().reverse().map(l => {
          const flags = [];
          if (!l.is_valid) flags.push("INV");
          if (l.is_in_lap) flags.push("IN");
          if (l.is_out_lap) flags.push("OUT");
          if (l.is_fcy_sc) flags.push("FCY");
          const badge = flags.length
            ? `<span class="tag tag-warn">${flags.join("/")}</span>`
            : `<span class="tag tag-ok">LIMPIA</span>`;
          return `
            <tr>
              <td>#${l.lap_number}</td>
              <td>${fmt(l.lap_time_s)}s</td>
              <td>${fmt(l.s1_s)}</td>
              <td>${fmt(l.s2_s)}</td>
              <td>${fmt(l.s3_s)}</td>
              <td>${fmt(l.fuel_used_l, 2)}</td>
              <td>${fmt(l.fl_wear_pct, 0)} / ${fmt(l.fr_wear_pct, 0)}</td>
              <td>${fmt(l.rl_wear_pct, 0)} / ${fmt(l.rr_wear_pct, 0)}</td>
              <td>${l.coasting_pct !== null && l.coasting_pct !== undefined ? fmt(l.coasting_pct, 1) + "%" : "--"}</td>
              <td>${l.max_brake_temp_c !== null && l.max_brake_temp_c !== undefined ? fmt(l.max_brake_temp_c, 0) + "°C" : "--"}</td>
              <td>${badge}</td>
            </tr>`;
        }).join("");
      }
    }

    document.getElementById("sessionSelect").addEventListener("change", loadDashboard);
    document.getElementById("modeSelect").addEventListener("change", loadDashboard);
    document.getElementById("refreshBtn").addEventListener("click", loadDashboard);
    loadDashboard();
  </script>
</body>
</html>
"""
