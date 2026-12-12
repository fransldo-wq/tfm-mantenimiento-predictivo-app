/* ==========================================================================
   TFM UNIR — Prototipo Apartado 4.5 (Frontend Interactivo)
   Conecta con los 8 endpoints REST de FastAPI sin datos simulados.
   ========================================================================== */

(() => {
  "use strict";

  const state = {
    metadata: null,
    timestamp: "2015-11-26 18:00:00",
    threshold: 0.989,
    amberThreshold: 0.50,
    fleetData: null,
    fleetFilter: "ALERTS",
    fleetSearch: "",
    selectedMachineId: null,
    machineDetail: null,
    shapMode: "component",
    lastCounterfactual: null,
    costFn: 20,
    costFp: 1,
    maxTechnicians: 3,
    activeView: "vista-1",
    benchmarkData: null,
  };

  const PLOTLY_CONFIG = {
    responsive: true,
    displayModeBar: false,
  };

  const BASE_FONT = {
    family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
    size: 11,
    color: "#334155",
  };

  // -------------------- Utilidades --------------------
  function $(id) {
    return document.getElementById(id);
  }

  function showToast(msg, isError = false) {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast ${isError ? "toast-error" : ""}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3400);
  }

  async function apiGet(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      let detail = `Error HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        if (err && err.detail) detail = err.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  async function apiPost(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      let detail = `Error HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        if (err && err.detail) detail = err.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function fmtPct(prob, decimals = 1) {
    if (prob === null || prob === undefined || Number.isNaN(Number(prob))) return "—";
    return `${(Number(prob) * 100).toFixed(decimals)}%`;
  }

  function fmtNum(val, decimals = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toFixed(decimals);
  }

  function fmtTsES(tsStr) {
    if (!tsStr || tsStr.length < 16) return tsStr || "—";
    const [d, t] = tsStr.split(" ");
    const [y, m, day] = d.split("-");
    return `${day}/${m}/${y} ${t.slice(0, 5)}`;
  }

  function statusBadgeHTML(status) {
    const clean = status === "ROJO" || status === "AMBAR" ? status : "VERDE";
    const label = clean === "AMBAR" ? "ÁMBAR" : clean;
    return `<span class="status-badge status-${clean}">${label}</span>`;
  }

  function statusBarColor(status) {
    if (status === "ROJO") return "#dc2626";
    if (status === "AMBAR") return "#d97706";
    return "#15803d";
  }

  function modeLabelForThreshold(tau) {
    if (Math.abs(tau - 0.989) < 0.0006) return "Equilibrado";
    if (Math.abs(tau - 0.945) < 0.0006) return "Máxima seguridad";
    if (Math.abs(tau - 0.5) < 0.0006) return "Sin calibrar (0,50)";
    return `Manual (${tau.toFixed(3)})`;
  }

  function updateHeaderBadges() {
    $("header-timestamp").textContent = fmtTsES(state.timestamp);
    const modeEl = $("header-mode-label");
    if (modeEl) modeEl.textContent = modeLabelForThreshold(state.threshold);
  }

  function syncDateInputsWithTimestamp(ts) {
    if (!ts || ts.length < 13) return;
    const [datePart, timePart] = ts.split(" ");
    const hourStr = timePart.slice(0, 2);
    $("custom-date-input").value = datePart;
    $("custom-hour-select").value = hourStr;

    const featured = $("featured-ts-select");
    const matching = Array.from(featured.options).find((o) => o.value === ts);
    if (matching) {
      featured.value = ts;
    }
  }

  function syncThresholdControls(tau) {
    state.threshold = Number(tau);
    $("threshold-slider").value = state.threshold.toFixed(3);
    $("threshold-display").textContent = state.threshold.toFixed(3);
    updateHeaderBadges();

    document.querySelectorAll(".preset-btn[data-threshold]").forEach((btn) => {
      const val = Number(btn.dataset.threshold);
      btn.classList.toggle("active", Math.abs(val - state.threshold) < 0.0006);
    });
  }

  function resizeVisiblePlots() {
    const section = $(state.activeView);
    if (!section || typeof Plotly === "undefined") return;
    section.querySelectorAll(".js-plotly-plot").forEach((el) => {
      try {
        Plotly.Plots.resize(el);
      } catch (_) {}
    });
  }

  // -------------------- Navegación entre vistas --------------------
  function switchView(viewId, updateHash = true) {
    state.activeView = viewId;
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      const isActive = tab.dataset.view === viewId;
      tab.classList.toggle("active", isActive);
      tab.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === viewId);
    });
    if (updateHash && window.location.hash !== `#${viewId}`) {
      history.replaceState(null, "", `#${viewId}`);
    }
    window.scrollTo({ top: 0, behavior: "instant" });

    if (viewId === "vista-2") {
      loadMachineDetailView(state.selectedMachineId);
    } else if (viewId === "vista-3") {
      loadEconomicAndShiftView();
    } else if (viewId === "vista-4") {
      ensurePredictPayloadInitialized();
    }

    requestAnimationFrame(() => setTimeout(resizeVisiblePlots, 60));
  }

  // -------------------- VISTA 1: Semáforo de Flota --------------------
  async function loadFleetView() {
    try {
      const q = new URLSearchParams({
        timestamp: state.timestamp,
        threshold: state.threshold.toFixed(3),
        amber_threshold: state.amberThreshold.toFixed(2),
      });
      const data = await apiGet(`/api/v1/fleet?${q.toString()}`);
      state.fleetData = data;
      state.timestamp = data.timestamp;
      updateHeaderBadges();
      syncDateInputsWithTimestamp(data.timestamp);

      // Si no hay máquina seleccionada o no existe, elegir la más crítica del instante
      if (!state.selectedMachineId && data.machines.length > 0) {
        state.selectedMachineId = data.machines[0].machine_id;
      }

      renderFleetKPIs(data);
      renderFleetGrid(data);
      renderFleetTable();
      populateMachineDropdown(data);
    } catch (err) {
      showToast(`No se pudo consultar la flota: ${err.message}`, true);
    }
  }

  function renderFleetKPIs(data) {
    $("kpi-red-count").textContent = `${data.red_count}`;
    $("kpi-red-meta").textContent = `${data.red_count}% de la flota · modo ${modeLabelForThreshold(data.threshold)}`;
    $("kpi-amber-count").textContent = `${data.amber_count}`;
    $("kpi-green-count").textContent = `${data.green_count}`;
    $("kpi-latency").textContent = `${data.latency_ms.toFixed(1)} ms`;
  }

  function renderFleetGrid(data) {
    const grid = $("fleet-grid");
    const byId = [...data.machines].sort((a, b) => a.machine_id - b.machine_id);
    const html = byId
      .map((m) => {
        const idLabel = `M${String(m.machine_id).padStart(2, "0")}`;
        const isSel = m.machine_id === state.selectedMachineId ? "selected-machine" : "";
        const actualTxt =
          m.actual_failure_48h === 1 ? `Fallo real 48h: ${m.actual_component_48h}` : "Sin fallo real en 48h";
        const tooltip = `${idLabel} (${m.model}, ${m.age} años) | Prob: ${fmtPct(m.prob_failure_48h, 2)} | Estado: ${m.status} | Comp: ${m.top_component} | ${actualTxt}`;
        const showComp = m.status !== "VERDE" ? `<span class="fleet-cell-comp">${m.top_component}</span>` : "";
        return `
          <button
            type="button"
            class="fleet-cell cell-${m.status} ${isSel}"
            data-machine-id="${m.machine_id}"
            title="${tooltip}"
            aria-label="${tooltip}"
          >
            <span class="fleet-cell-id font-mono-num">${idLabel}</span>
            <span class="fleet-cell-prob font-mono-num">${fmtPct(m.prob_failure_48h, 1)}</span>
            ${showComp}
          </button>
        `;
      })
      .join("");
    grid.innerHTML = html;

    grid.querySelectorAll(".fleet-cell").forEach((cell) => {
      cell.addEventListener("click", () => {
        const mid = Number(cell.dataset.machineId);
        openMachineDiagnostics(mid);
      });
    });
  }

  function renderFleetTable() {
    const tbody = $("fleet-table-body");
    if (!state.fleetData) return;

    const search = state.fleetSearch.trim().toLowerCase();
    let rows = state.fleetData.machines;

    if (state.fleetFilter === "ALERTS") {
      rows = rows.filter((m) => m.status === "ROJO" || m.status === "AMBAR");
    } else if (state.fleetFilter === "ROJO" || state.fleetFilter === "AMBAR") {
      rows = rows.filter((m) => m.status === state.fleetFilter);
    }

    if (search) {
      rows = rows.filter((m) => {
        const idStr = `m${String(m.machine_id).padStart(2, "0")} ${m.machine_id}`;
        return (
          idStr.includes(search) ||
          m.model.toLowerCase().includes(search) ||
          m.top_component.toLowerCase().includes(search) ||
          m.status.toLowerCase().includes(search)
        );
      });
    }

    if (rows.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="8" class="text-center py-6 text-slate-500">
            No hay máquinas que coincidan con el filtro seleccionado en este instante.
          </td>
        </tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((m) => {
        const idLabel = `M${String(m.machine_id).padStart(2, "0")}`;
        const pct = Math.min(100, Math.max(0, m.prob_failure_48h * 100));
        const compProb = m.component_probs[m.top_component] ?? 0;
        const actualBadge =
          m.actual_failure_48h === 1
            ? `<span class="inline-flex items-center px-2 py-0.5 rounded bg-red-50 text-red-800 border border-red-200 font-mono-num text-[11px] font-bold">Sí (${m.actual_component_48h})</span>`
            : `<span class="text-slate-400 text-xs">No</span>`;
        return `
          <tr>
            <td class="font-mono-num font-bold text-slate-900">${idLabel}</td>
            <td class="text-slate-600">${m.model} · <span class="font-mono-num">${m.age}a</span></td>
            <td>
              <div class="flex items-center gap-2">
                <span class="font-mono-num font-bold text-slate-900 w-14">${fmtPct(m.prob_failure_48h, 2)}</span>
                <span class="prob-bar-track">
                  <span class="prob-bar-fill" style="width:${pct.toFixed(1)}%;background:${statusBarColor(m.status)};"></span>
                </span>
              </div>
            </td>
            <td>${statusBadgeHTML(m.status)}</td>
            <td>
              <span class="font-mono-num font-bold text-[#0f3d6e]">${m.top_component}</span>
              <span class="text-xs text-slate-500 font-mono-num">(${fmtPct(compProb, 1)})</span>
            </td>
            <td class="font-mono-num text-xs text-slate-600 whitespace-nowrap">
              ${m.volt.toFixed(0)}V · ${m.rotate.toFixed(0)}rpm · ${m.pressure.toFixed(0)}psi · ${m.vibration.toFixed(1)}mm/s
            </td>
            <td>${actualBadge}</td>
            <td class="text-right">
              <button type="button" class="btn-secondary !py-1 !px-2.5 !text-xs open-diag-btn" data-machine-id="${m.machine_id}">
                Diagnosticar →
              </button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".open-diag-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        openMachineDiagnostics(Number(btn.dataset.machineId));
      });
    });
  }

  function populateMachineDropdown(data) {
    const sel = $("machine-select");
    const prev = state.selectedMachineId;
    sel.innerHTML = data.machines
      .map((m) => {
        const idLabel = `M${String(m.machine_id).padStart(2, "0")}`;
        const st = m.status === "AMBAR" ? "ÁMBAR" : m.status;
        return `<option value="${m.machine_id}">${idLabel} (${m.model}) — ${st} · ${fmtPct(m.prob_failure_48h, 2)} · ${m.top_component}</option>`;
      })
      .join("");
    if (prev) {
      sel.value = String(prev);
    }
  }

  function openMachineDiagnostics(machineId) {
    state.selectedMachineId = machineId;
    if ($("machine-select")) {
      $("machine-select").value = String(machineId);
    }
    if (state.fleetData) {
      renderFleetGrid(state.fleetData);
    }
    switchView("vista-2");
  }

  // -------------------- VISTA 2: Diagnóstico, SHAP y Contrafáctico --------------------
  async function loadMachineDetailView(machineId) {
    if (!machineId) {
      if (state.fleetData && state.fleetData.machines.length > 0) {
        machineId = state.fleetData.machines[0].machine_id;
      } else {
        machineId = 1;
      }
    }
    state.selectedMachineId = Number(machineId);
    $("machine-select").value = String(state.selectedMachineId);

    try {
      const q = new URLSearchParams({
        timestamp: state.timestamp,
        threshold: state.threshold.toFixed(3),
        amber_threshold: state.amberThreshold.toFixed(2),
        history_hours: "72",
      });
      const detail = await apiGet(`/api/v1/machines/${state.selectedMachineId}?${q.toString()}`);
      state.machineDetail = detail;
      state.shapMode = detail.status === "VERDE" || !detail.shap_component ? "global" : "component";

      renderMachineSummary(detail);
      renderComponentsChart(detail);
      renderShapChart(detail);
      renderSensorPlots(detail);
      resetCounterfactualControls(detail);
      await runCounterfactualSimulation();
    } catch (err) {
      showToast(`Error al cargar máquina M${machineId}: ${err.message}`, true);
    }
  }

  function renderMachineSummary(d) {
    $("m-detail-prob").textContent = fmtPct(d.prob_failure_48h, 2);
    const stEl = $("m-detail-status");
    stEl.className = `status-badge status-${d.status}`;
    stEl.textContent = d.status === "AMBAR" ? "ÁMBAR" : d.status;

    const sortedComps = Object.entries(d.component_probs || {}).sort((a, b) => b[1] - a[1]);
    const topP = d.component_probs[d.top_component] ?? 0;
    const secondComp = sortedComps.length > 1 && sortedComps[1][1] >= 0.10 ? sortedComps[1] : null;
    $("m-detail-comp").textContent = `${d.top_component} (${fmtPct(topP, 1)})`;
    $("m-detail-model-age").textContent = secondComp
      ? `Vigilar también: ${secondComp[0]} (${fmtPct(secondComp[1], 1)}) · ${d.model} · ${d.age} años`
      : `${d.model} · Antigüedad ${d.age} años`;

    $("m-detail-actual").textContent =
      d.actual_failure_48h === 1 ? `Fallo real: ${d.actual_component_48h}` : "Sin fallo real en 48 h";
    const totalErrs = Object.values(d.recent_errors_24h || {}).reduce((a, b) => a + b, 0);
    $("m-detail-errors-summary").textContent = `Avisos últimos 24 h: ${totalErrs}`;

    const totalShapMs = (d.shap?.shap_ms || 0) + (d.shap_component?.shap_ms || 0);
    $("m-detail-latencies").textContent = `${d.latency_ms.toFixed(2)} ms / ${totalShapMs.toFixed(2)} ms`;
    $("telemetry-forecast-note").textContent = d.telemetry.forecast_note;

    const compModeBtn = $("shap-mode-component");
    if (compModeBtn) {
      compModeBtn.textContent = `Motivos de ${d.top_component}`;
    }

    const mhGrid = $("maint-hours-grid");
    mhGrid.innerHTML = ["comp1", "comp2", "comp3", "comp4"]
      .map((c) => {
        const hrs = d.maintenance_hours[c] ?? 0;
        const isTop = c === d.top_component;
        return `
          <div class="rounded-lg border ${isTop ? "border-[#0f3d6e] bg-blue-50/70" : "border-slate-200 bg-slate-50"} p-2 text-center">
            <div class="text-[11px] font-bold ${isTop ? "text-[#0f3d6e]" : "text-slate-600"}">${c}</div>
            <div class="font-mono-num text-xs font-extrabold text-slate-900 mt-0.5">${hrs.toFixed(0)} h</div>
          </div>
        `;
      })
      .join("");
  }

  function renderComponentsChart(d) {
    const comps = ["comp4", "comp3", "comp2", "comp1"];
    const vals = comps.map((c) => (d.component_probs[c] ?? 0) * 100);
    const colors = comps.map((c) => {
      if (c === d.top_component) return "#0f3d6e";
      return (d.component_probs[c] ?? 0) >= 0.10 ? "#60a5fa" : "#94a3b8";
    });

    const trace = {
      type: "bar",
      orientation: "h",
      y: comps,
      x: vals,
      marker: { color: colors, line: { width: 0 } },
      text: vals.map((v) => `${v.toFixed(1)}%`),
      textposition: "outside",
      cliponaxis: false,
      hovertemplate: "<b>%{y}</b><br>Probabilidad condicionada: %{x:.2f}%<extra></extra>",
    };

    const layout = {
      font: BASE_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#ffffff",
      margin: { l: 55, r: 55, t: 10, b: 32 },
      xaxis: {
        title: { text: "Probabilidad (%)", font: { size: 11 } },
        range: [0, 112],
        gridcolor: "#e2e8f0",
        zerolinecolor: "#cbd5e1",
      },
      yaxis: { automargin: true },
    };

    Plotly.newPlot("chart-components", [trace], layout, PLOTLY_CONFIG);
  }

  function formatFeatureValue(feat, val) {
    if (feat.startsWith("volt")) {
      return feat.includes("_std_") ? `±${val.toFixed(1)} V` : `${val.toFixed(1)} V`;
    }
    if (feat.startsWith("rotate")) {
      return feat.includes("_std_") ? `±${val.toFixed(0)} RPM` : `${val.toFixed(0)} RPM`;
    }
    if (feat.startsWith("pressure")) {
      return feat.includes("_std_") ? `±${val.toFixed(1)} psi` : `${val.toFixed(1)} psi`;
    }
    if (feat.startsWith("vibration")) {
      return feat.includes("_std_") ? `±${val.toFixed(1)} mm/s` : `${val.toFixed(1)} mm/s`;
    }
    if (feat.startsWith("hours_since_maint_")) {
      return `${Math.round(val).toLocaleString("es-ES")} h`;
    }
    if (feat.startsWith("error")) {
      const n = Math.round(val);
      return n === 1 ? "1 aviso" : `${n} avisos`;
    }
    if (feat === "age") {
      return `${Math.round(val)} años`;
    }
    if (feat.startsWith("model_") || /^comp[1-4]$/.test(feat)) {
      return val >= 0.5 ? "Sí" : "No";
    }
    return String(val);
  }

  function renderShapChart(d) {
    const useComp = state.shapMode === "component" && d.shap_component && d.shap_component.top_factors;
    const activeShap = useComp ? d.shap_component : d.shap;
    const compName = d.top_component;
    const topP = d.component_probs[compName] ?? 0;

    // Actualizar botones de modo SHAP
    document.querySelectorAll(".shap-mode-btn").forEach((btn) => {
      const active = btn.dataset.shapMode === (useComp ? "component" : "global");
      btn.className = active
        ? "shap-mode-btn px-2.5 py-1 rounded-md bg-white text-[#0f3d6e] shadow-sm"
        : "shap-mode-btn px-2.5 py-1 rounded-md text-slate-600";
    });

    if ($("shap-panel-title")) {
      $("shap-panel-title").textContent = useComp
        ? `¿Por qué se diagnostica ${compName}? (Motivos principales)`
        : "¿Por qué salta esta alerta? (Riesgo global a 48 h)";
    }
    if ($("shap-panel-subtitle")) {
      $("shap-panel-subtitle").textContent = useComp
        ? `Lecturas de planta y horas que apuntan directamente a ${compName} (rojo) o lo descartan (azul).`
        : "Factores de toda la máquina que empujan el riesgo global de avería al alza (rojo) o lo contienen (azul).";
    }
    if ($("shap-meta-badge")) {
      $("shap-meta-badge").textContent = `${activeShap.shap_ms.toFixed(1)} ms`;
    }

    // Resumen automático en 1 línea comprensible para jefe de mantenimiento
    const summaryEl = $("shap-plain-summary");
    if (summaryEl) {
      const topPos = activeShap.top_factors
        .filter((f) => f.shap_value > 0.15 && !f.feature.startsWith("model_"))
        .slice(0, 3);
      const sortedComps = Object.entries(d.component_probs || {}).sort((a, b) => b[1] - a[1]);
      const secondComp = sortedComps.length > 1 && sortedComps[1][1] >= 0.10 ? sortedComps[1] : null;

      if (topPos.length > 0) {
        const bullets = topPos.map(
          (f) => `<strong>${f.label_es}</strong> (${formatFeatureValue(f.feature, f.value)})`
        );
        const lead = useComp
          ? `<strong>Resumen para ${compName} (${fmtPct(topP, 1)}):</strong> `
          : `<strong>Resumen alerta global (${fmtPct(d.prob_failure_48h, 1)}):</strong> `;
        const extra =
          useComp && secondComp
            ? ` · <span class="text-[#0f3d6e] font-semibold">Vigilar también ${secondComp[0]} (${fmtPct(secondComp[1], 1)})</span>.`
            : ".";
        summaryEl.innerHTML = `${lead}impulsado principalmente por ${bullets.join(" · ")}${extra}`;
      } else {
        summaryEl.innerHTML = `<strong>Resumen:</strong> sin factores críticos destacados en este momento (${d.status}).`;
      }
    }

    const factors = [...activeShap.top_factors].reverse();
    const labels = factors.map((f) => `${f.label_es} · ${formatFeatureValue(f.feature, f.value)}`);
    const values = factors.map((f) => f.shap_value);
    const colors = values.map((v) => (v >= 0 ? "#dc2626" : "#2563eb"));
    const custom = factors.map((f) => [formatFeatureValue(f.feature, f.value), f.direction, f.feature]);

    const trace = {
      type: "bar",
      orientation: "h",
      y: labels,
      x: values,
      customdata: custom,
      marker: { color: colors },
      text: values.map((v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2))),
      textposition: "outside",
      cliponaxis: false,
      hovertemplate:
        "<b>%{y}</b><br>" +
        "Valor medido: %{customdata[0]}<br>" +
        "Impacto SHAP: %{x:+.4f} (%{customdata[1]})<br>" +
        "Variable: %{customdata[2]}<extra></extra>",
    };

    const maxAbs = Math.max(0.5, ...values.map((v) => Math.abs(v))) * 1.28;
    const xTitle = useComp
      ? `Peso sobre ${compName} (rojo apunta a ${compName} · azul lo descarta)`
      : "Peso sobre el riesgo global 48 h (rojo aumenta riesgo · azul lo reduce)";

    const layout = {
      font: BASE_FONT,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#ffffff",
      margin: { l: 275, r: 54, t: 8, b: 36 },
      xaxis: {
        title: { text: xTitle, font: { size: 11 } },
        range: [-maxAbs, maxAbs],
        gridcolor: "#e2e8f0",
        zeroline: true,
        zerolinecolor: "#475569",
        zerolinewidth: 1.5,
      },
      yaxis: { automargin: true, tickfont: { size: 10.5 } },
    };

    Plotly.newPlot("chart-shap", [trace], layout, PLOTLY_CONFIG);
  }

  const HEALTHY_BANDS = {
    volt: { low: 145, high: 196, mean: 170.5 },
    rotate: { low: 362, high: 532, mean: 447.7 },
    pressure: { low: 84, high: 119, mean: 100.8 },
    vibration: { low: 32, high: 49, mean: 40.3 },
  };

  function rollingMean(arr, windowSize) {
    return arr.map((_, i) => {
      const start = Math.max(0, i - windowSize + 1);
      let sum = 0;
      for (let j = start; j <= i; j++) sum += arr[j];
      return Number((sum / (i - start + 1)).toFixed(2));
    });
  }

  function renderSensorPlots(d) {
    const histTs = d.telemetry.history_timestamps;
    const futTs = d.telemetry.forecast_timestamps;
    const lastHistTs = histTs[histTs.length - 1];
    const sensorKeys = ["volt", "rotate", "pressure", "vibration"];
    const topShap = d.shap?.top_factors || [];

    sensorKeys.forEach((key) => {
      const s = d.telemetry.sensors[key];
      const band = HEALTHY_BANDS[key];
      const ma12 = rollingMean(s.history_values, 12);
      const ma3 = rollingMean(s.history_values, 3);
      const curMa12 = ma12[ma12.length - 1];
      const curMa3 = ma3[ma3.length - 1];
      const lastHistVal = s.history_values[s.history_values.length - 1];

      const shapPos = topShap
        .filter((f) => f.feature.startsWith(key) && f.shap_value > 0.45)
        .reduce((acc, f) => acc + f.shap_value, 0);
      const ma12OutLow = curMa12 < band.low;
      const ma12OutHigh = curMa12 > band.high;
      const ma12OutOfBand = ma12OutLow || ma12OutHigh;
      const recentOutOfBand =
        curMa3 < band.low ||
        curMa3 > band.high ||
        ((lastHistVal < band.low || lastHistVal > band.high) && shapPos > 0);
      const isAnomalous = ma12OutOfBand || recentOutOfBand || shapPos >= 0.7;

      // Actualizar insignia y borde de tarjeta del sensor
      const cardEl = $(`sensor-card-${key}`);
      const badgeEl = $(`sensor-badge-${key}`);
      if (cardEl && badgeEl) {
        if (isAnomalous) {
          cardEl.className = "border-2 border-red-400 rounded-lg p-3 bg-red-50/20 transition";
          badgeEl.className = "status-badge status-ROJO";
          if (ma12OutHigh) {
            badgeEl.textContent = `Elevado · media 12h: ${curMa12.toFixed(1)} ${s.unit}`;
          } else if (ma12OutLow) {
            badgeEl.textContent = `Bajo · media 12h: ${curMa12.toFixed(1)} ${s.unit}`;
          } else if (Math.abs(curMa3 - band.mean) >= Math.abs(curMa12 - band.mean)) {
            const recentTxt = curMa3 >= band.mean ? "Repunte reciente" : "Caída reciente";
            badgeEl.textContent = `${recentTxt} · media 3h: ${curMa3.toFixed(1)} ${s.unit}`;
          } else {
            const trendTxt = curMa12 >= band.mean ? "Tendencia alta" : "Tendencia baja";
            badgeEl.textContent = `${trendTxt} · media 12h: ${curMa12.toFixed(1)} ${s.unit}`;
          }
        } else {
          cardEl.className = "border border-slate-200 rounded-lg p-3 bg-white transition";
          badgeEl.className = "status-badge status-VERDE";
          badgeEl.textContent = `Normal · media 12h: ${curMa12.toFixed(1)} ${s.unit}`;
        }
      }

      const futX = [lastHistTs, ...futTs];
      const p10 = [curMa12, ...s.forecast_p10];
      const p50 = [curMa12, ...s.forecast_p50];
      const p90 = [curMa12, ...s.forecast_p90];

      const actX = [];
      const actY = [];
      s.actual_future_values.forEach((v, idx) => {
        if (v !== null && v !== undefined) {
          actX.push(futTs[idx]);
          actY.push(v);
        }
      });

      const trendColor = isAnomalous ? "#dc2626" : "#0f3d6e";
      const traces = [
        {
          name: "Lectura horaria",
          type: "scatter",
          mode: "lines",
          x: histTs,
          y: s.history_values,
          line: { color: "rgba(100, 116, 139, 0.45)", width: 1.2 },
          hovertemplate: "%{x}<br>Hora: <b>%{y} " + s.unit + "</b><extra>Lectura horaria</extra>",
        },
        {
          name: "Tendencia 12 h",
          type: "scatter",
          mode: "lines",
          x: histTs,
          y: ma12,
          line: { color: trendColor, width: 2.8 },
          hovertemplate: "%{x}<br>Media 12 h: <b>%{y} " + s.unit + "</b><extra>Tendencia 12 h</extra>",
        },
        {
          name: "P90",
          type: "scatter",
          mode: "lines",
          x: futX,
          y: p90,
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip",
        },
        {
          name: "Banda P10–P90",
          type: "scatter",
          mode: "lines",
          x: futX,
          y: p10,
          fill: "tonexty",
          fillcolor: "rgba(37, 99, 235, 0.14)",
          line: { width: 0 },
          hoverinfo: "skip",
        },
        {
          name: "Previsión P50",
          type: "scatter",
          mode: "lines",
          x: futX,
          y: p50,
          line: { color: "#2563eb", width: 2, dash: "dash" },
          hovertemplate: "%{x}<br>P50: <b>%{y} " + s.unit + "</b><extra>Previsión 24 h</extra>",
        },
      ];

      if (actX.length > 0) {
        traces.push({
          name: "Real test 24 h",
          type: "scatter",
          mode: "lines",
          x: actX,
          y: actY,
          line: { color: "#d97706", width: 1.8, dash: "dot" },
          hovertemplate: "%{x}<br>Real: <b>%{y} " + s.unit + "</b><extra>Observado en test</extra>",
        });
      }

      // Eje Y enfocado en histórico + rango sano + real (evita que el cono P10-P90 aplaste la curva)
      const focusVals = [...s.history_values, band.low, band.high, ...actY];
      const fMin = Math.min(...focusVals);
      const fMax = Math.max(...focusVals);
      const pad = Math.max((fMax - fMin) * 0.14, (band.high - band.low) * 0.12);

      const layout = {
        font: BASE_FONT,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        margin: { l: 46, r: 14, t: 8, b: 30 },
        showlegend: false,
        xaxis: {
          gridcolor: "#f1f5f9",
          nticks: 6,
          tickfont: { size: 10 },
        },
        yaxis: {
          range: [fMin - pad, fMax + pad],
          gridcolor: "#e2e8f0",
          tickfont: { size: 10 },
        },
        shapes: [
          {
            type: "rect",
            xref: "paper",
            x0: 0,
            x1: 1,
            yref: "y",
            y0: band.low,
            y1: band.high,
            fillcolor: "rgba(21, 128, 61, 0.08)",
            line: { color: "rgba(21, 128, 61, 0.35)", width: 1, dash: "dot" },
            layer: "below",
          },
          {
            type: "line",
            x0: lastHistTs,
            x1: lastHistTs,
            y0: 0,
            y1: 1,
            yref: "paper",
            line: { color: "#64748b", width: 1.3, dash: "dash" },
          },
        ],
      };

      Plotly.newPlot(`sensor-plot-${key}`, traces, layout, PLOTLY_CONFIG);
    });
  }

  function resetCounterfactualControls(detail) {
    document.querySelectorAll(".cf-comp-cb").forEach((cb) => {
      cb.checked = false;
    });
    $("cf-clear-errors").checked = false;
    document.querySelectorAll(".cf-sensor-slider").forEach((sl) => {
      sl.value = "0";
      $(`cf-val-${sl.dataset.sensor}`).textContent = "0.0";
    });

    if (detail) {
      ["comp1", "comp2", "comp3", "comp4"].forEach((c) => {
        const hrs = detail.maintenance_hours?.[c] ?? 0;
        $(`cf-h-${c}`).textContent = `${hrs.toFixed(0)} h`;
      });
      const totalErr = Object.values(detail.recent_errors_24h || {}).reduce((a, b) => a + b, 0);
      $("cf-errors-badge").textContent = `(${totalErr} activos)`;
    }
  }

  function gatherCounterfactualPayload() {
    const replaceComps = Array.from(document.querySelectorAll(".cf-comp-cb:checked")).map((cb) => cb.value);
    const clearErrors = $("cf-clear-errors").checked;
    const sensorDeltas = {};
    document.querySelectorAll(".cf-sensor-slider").forEach((sl) => {
      const val = Number(sl.value);
      if (Math.abs(val) > 1e-6) {
        sensorDeltas[sl.dataset.sensor] = val;
      }
    });
    return {
      timestamp: state.timestamp,
      replace_comps: replaceComps,
      clear_errors: clearErrors,
      sensor_deltas: sensorDeltas,
      threshold: state.threshold,
      amber_threshold: state.amberThreshold,
    };
  }

  async function runCounterfactualSimulation() {
    if (!state.selectedMachineId) return;
    try {
      const payload = gatherCounterfactualPayload();
      const res = await apiPost(`/api/v1/machines/${state.selectedMachineId}/counterfactual`, payload);
      state.lastCounterfactual = res;
      renderCounterfactualResult(res);
    } catch (err) {
      showToast(`Error en simulación contrafáctica: ${err.message}`, true);
    }
  }

  function renderCounterfactualResult(res) {
    $("cf-prob-before").textContent = fmtPct(res.prob_before, 2);
    const sb = $("cf-status-before");
    sb.className = `status-badge status-${res.status_before}`;
    sb.textContent = res.status_before === "AMBAR" ? "ÁMBAR" : res.status_before;

    $("cf-prob-after").textContent = fmtPct(res.prob_after, 2);
    const sa = $("cf-status-after");
    sa.className = `status-badge status-${res.status_after}`;
    sa.textContent = res.status_after === "AMBAR" ? "ÁMBAR" : res.status_after;

    const redPct = Number(res.risk_reduction_pct);
    const sign = redPct > 0 ? "-" : redPct < 0 ? "+" : "";
    $("cf-reduction-pct").textContent = `${sign}${Math.abs(redPct).toFixed(1)}%`;
    $("cf-latency-badge").textContent = `Recálculo CPU: ${res.latency_ms.toFixed(2)} ms`;

    $("cf-auto-summary").textContent = res.auto_recommendation?.summary_es || "—";

    const listEl = $("cf-changes-list");
    if (!res.changes_applied || res.changes_applied.length === 0) {
      listEl.innerHTML = `<li class="text-slate-500">Sin intervención aplicada (escenario base). Selecciona una acción o pulsa «Aplicar recomendación mínima».</li>`;
    } else {
      listEl.innerHTML = res.changes_applied.map((txt) => `<li>${txt}</li>`).join("");
    }
  }

  async function applyAutoCounterfactual() {
    if (!state.lastCounterfactual || !state.lastCounterfactual.auto_recommendation) {
      await runCounterfactualSimulation();
    }
    const rec = state.lastCounterfactual?.auto_recommendation;
    if (!rec) return;

    document.querySelectorAll(".cf-comp-cb").forEach((cb) => {
      cb.checked = cb.value === rec.replace_comp;
    });
    $("cf-clear-errors").checked = Boolean(rec.clear_errors);
    document.querySelectorAll(".cf-sensor-slider").forEach((sl) => {
      sl.value = "0";
      $(`cf-val-${sl.dataset.sensor}`).textContent = "0.0";
    });

    await runCounterfactualSimulation();
    showToast(`Recomendación mínima aplicada: sustituir ${rec.replace_comp}${rec.clear_errors ? " + limpiar alarmas" : ""}.`);
  }

  // -------------------- VISTA 3: Política Económica (4.4) y Planificador PuLP --------------------
  async function loadEconomicAndShiftView() {
    try {
      const ecoQ = new URLSearchParams({
        cost_fn: String(state.costFn),
        cost_fp: String(state.costFp),
        threshold: state.threshold.toFixed(3),
      });
      const [ecoData, shiftData] = await Promise.all([
        apiGet(`/api/v1/economic/policy?${ecoQ.toString()}`),
        apiPost("/api/v1/optimize/shift", {
          timestamp: state.timestamp,
          max_technicians: state.maxTechnicians,
          cost_fn: state.costFn,
          cost_fp: state.costFp,
          threshold: state.threshold,
          amber_threshold: state.amberThreshold,
        }),
      ]);

      renderEconomicPolicy(ecoData);
      renderShiftPlan(shiftData);
    } catch (err) {
      showToast(`Error al calcular política económica / turno: ${err.message}`, true);
    }
  }

  function renderEconomicPolicy(data) {
    const base = data.baseline_050_policy;
    const cal = data.calibrated_policy;

    $("eco-tau-header").textContent = cal.threshold.toFixed(3);
    const savedPct = data.cost_reduction_vs_050_pct;
    $("eco-savings-pill").textContent = `Ahorro económico: -${savedPct.toFixed(2)}% (${cal.relative_cost.toFixed(0)} vs ${base.relative_cost.toFixed(0)})`;

    const rows = [
      ["Intervenciones totales (cooldown 48 h)", base.interventions_total, cal.interventions_total],
      ["Intervenciones justificadas (TP evento)", base.interventions_justified, cal.interventions_justified],
      ["Intervenciones innecesarias (FP evento)", base.interventions_unnecessary, cal.interventions_unnecessary],
      ["Fallos reales detectados / evaluados", `${base.failures_detected} / ${base.failures_evaluated}`, `${cal.failures_detected} / ${cal.failures_evaluated}`],
      ["Fallos no anticipados (FN evento)", base.failures_missed, cal.failures_missed],
      ["Precisión por evento", fmtPct(base.event_precision, 2), fmtPct(cal.event_precision, 2)],
      ["Sensibilidad (Recall) por evento", fmtPct(base.event_recall, 2), fmtPct(cal.event_recall, 2)],
      ["F2-Score por evento", fmtNum(base.event_f2, 4), fmtNum(cal.event_f2, 4)],
      [
        `Coste relativo total (${data.cost_fn}:${data.cost_fp})`,
        `<span class="font-bold text-red-700">${base.relative_cost.toFixed(1)}</span>`,
        `<span class="font-extrabold text-emerald-700">${cal.relative_cost.toFixed(1)}</span>`,
      ],
    ];

    $("eco-comparison-tbody").innerHTML = rows
      .map(
        ([label, vBase, vCal]) => `
        <tr>
          <td class="font-medium text-slate-800">${label}</td>
          <td class="text-right font-mono-num text-slate-600">${vBase}</td>
          <td class="text-right font-mono-num font-bold text-[#0f3d6e]">${vCal}</td>
        </tr>
      `
      )
      .join("");

    const traceBase = {
      name: "Base (τ = 0,50)",
      type: "bar",
      x: ["Coste Relativo", "Interv. Innecesarias (FP)", "Interv. Totales"],
      y: [base.relative_cost, base.interventions_unnecessary, base.interventions_total],
      marker: { color: "#94a3b8" },
      text: [base.relative_cost.toFixed(0), base.interventions_unnecessary, base.interventions_total],
      textposition: "outside",
      cliponaxis: false,
    };

    const traceCal = {
      name: `Calibrada (τ = ${cal.threshold.toFixed(3)})`,
      type: "bar",
      x: ["Coste Relativo", "Interv. Innecesarias (FP)", "Interv. Totales"],
      y: [cal.relative_cost, cal.interventions_unnecessary, cal.interventions_total],
      marker: { color: "#0f3d6e" },
      text: [cal.relative_cost.toFixed(0), cal.interventions_unnecessary, cal.interventions_total],
      textposition: "outside",
      cliponaxis: false,
    };

    const maxY = Math.max(base.relative_cost, base.interventions_total, cal.relative_cost, 10) * 1.18;
    Plotly.newPlot(
      "chart-economic-policy",
      [traceBase, traceCal],
      {
        font: BASE_FONT,
        barmode: "group",
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        margin: { l: 42, r: 16, t: 30, b: 36 },
        legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center" },
        yaxis: { range: [0, maxY], gridcolor: "#e2e8f0" },
      },
      PLOTLY_CONFIG
    );
  }

  function renderShiftPlan(opt) {
    const stBadge = $("solver-status-badge");
    stBadge.className = `status-badge ${opt.solver_status === "Optimal" ? "status-VERDE" : "status-AMBAR"}`;
    stBadge.textContent = `Solver: ${opt.solver_status}`;
    $("solver-time-badge").textContent = `Resolución PuLP: ${opt.solver_time_ms.toFixed(1)} ms`;

    $("shift-selected-kpi").textContent = `${opt.selected_count} / ${opt.max_technicians}`;
    $("shift-candidates-meta").textContent = `${opt.candidates_evaluated} candidatas evaluadas (p ≥ 0,15)`;
    $("shift-deferred-kpi").textContent = `${opt.deferred_count}`;
    $("shift-cost-noaction").textContent = opt.expected_cost_no_action.toFixed(1);
    $("shift-cost-saved").textContent = `-${opt.expected_cost_saved.toFixed(1)}`;
    $("shift-cost-saved-pct").textContent = `-${opt.expected_cost_reduction_pct.toFixed(1)}% vs. no intervenir`;

    $("selected-orders-count").textContent = `${opt.selected_count} órdenes`;
    $("deferred-orders-count").textContent = `${opt.deferred_count} en espera`;

    // Gráfico comparativo Sin Actuar vs Plan Óptimo
    const maxVal = Math.max(opt.expected_cost_no_action, opt.expected_cost_optimal, 10) * 1.2;
    Plotly.newPlot(
      "chart-shift-cost",
      [
        {
          type: "bar",
          x: ["Sin actuar en este turno", `Plan óptimo PuLP (K=${opt.max_technicians})`],
          y: [opt.expected_cost_no_action, opt.expected_cost_optimal],
          marker: { color: ["#dc2626", "#15803d"] },
          width: [0.46, 0.46],
          text: [
            `${opt.expected_cost_no_action.toFixed(1)} u.c.`,
            `${opt.expected_cost_optimal.toFixed(1)} u.c. (-${opt.expected_cost_reduction_pct.toFixed(1)}%)`,
          ],
          textposition: "outside",
          cliponaxis: false,
        },
      ],
      {
        font: BASE_FONT,
        title: {
          text: `<b>Coste Esperado del Turno</b> (${fmtTsES(opt.timestamp)})`,
          font: { size: 12, color: "#0f172a" },
        },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        margin: { l: 48, r: 20, t: 36, b: 36 },
        yaxis: {
          title: { text: "Coste relativo esperado (u.c.)", font: { size: 11 } },
          range: [0, maxVal],
          gridcolor: "#e2e8f0",
        },
      },
      PLOTLY_CONFIG
    );

    // Tabla de órdenes seleccionadas
    const selTbody = $("shift-selected-tbody");
    if (opt.selected_orders.length === 0) {
      selTbody.innerHTML = `<tr><td colspan="7" class="text-center py-5 text-slate-500">Sin órdenes asignadas (aumenta K o selecciona un instante con alertas).</td></tr>`;
    } else {
      selTbody.innerHTML = opt.selected_orders
        .map(
          (o) => `
          <tr>
            <td class="font-mono-num font-extrabold text-[#0f3d6e]">#${o.priority_rank}</td>
            <td>
              <button type="button" class="font-mono-num font-bold text-[#0f3d6e] underline hover:text-blue-700 jump-machine-btn" data-machine-id="${o.machine_id}">
                M${String(o.machine_id).padStart(2, "0")}
              </button>
              <span class="text-xs text-slate-500 ml-1">${o.model}</span>
            </td>
            <td class="font-mono-num font-bold">${fmtPct(o.prob_failure_48h, 2)}</td>
            <td>${statusBadgeHTML(o.status)}</td>
            <td class="font-mono-num font-bold text-slate-800">${o.recommended_component}</td>
            <td class="text-right font-mono-num text-slate-700">${o.expected_fail_cost.toFixed(2)}</td>
            <td class="text-right font-mono-num font-bold text-emerald-700">+${o.expected_net_savings.toFixed(2)}</td>
          </tr>
        `
        )
        .join("");
    }

    // Tabla de diferidas
    const defTbody = $("shift-deferred-tbody");
    if (opt.deferred_alerts.length === 0) {
      defTbody.innerHTML = `<tr><td colspan="5" class="text-center py-5 text-slate-500">Todas las alertas rentables quedan cubiertas con K = ${opt.max_technicians}.</td></tr>`;
    } else {
      defTbody.innerHTML = opt.deferred_alerts
        .map(
          (o) => `
          <tr>
            <td>
              <button type="button" class="font-mono-num font-bold text-slate-800 underline hover:text-[#0f3d6e] jump-machine-btn" data-machine-id="${o.machine_id}">
                M${String(o.machine_id).padStart(2, "0")}
              </button>
            </td>
            <td class="font-mono-num font-semibold">${fmtPct(o.prob_failure_48h, 2)}</td>
            <td>${statusBadgeHTML(o.status)}</td>
            <td class="font-mono-num text-slate-700">${o.recommended_component}</td>
            <td class="text-right font-mono-num font-bold text-amber-800">${o.expected_fail_cost.toFixed(2)}</td>
          </tr>
        `
        )
        .join("");
    }

    document.querySelectorAll(".jump-machine-btn").forEach((btn) => {
      btn.addEventListener("click", () => openMachineDiagnostics(Number(btn.dataset.machineId)));
    });
  }

  // -------------------- VISTA 4: Benchmark API y Probador POST /api/v1/predict --------------------
  async function runLatencyBenchmark() {
    const btn = $("run-bench-btn");
    const runs = Number($("bench-runs-select").value) || 10;
    btn.disabled = true;
    btn.textContent = "Midiendo...";

    const mlTimes = [];
    const httpTimes = [];
    try {
      const q = new URLSearchParams({
        timestamp: state.timestamp,
        threshold: state.threshold.toFixed(3),
      });
      for (let i = 0; i < runs; i++) {
        const t0 = performance.now();
        const res = await apiGet(`/api/v1/fleet?${q.toString()}`);
        const totalMs = performance.now() - t0;
        mlTimes.push(Number(res.latency_ms));
        httpTimes.push(Number(totalMs.toFixed(2)));
      }

      const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
      const sortedMl = [...mlTimes].sort((a, b) => a - b);
      const p95Idx = Math.min(sortedMl.length - 1, Math.ceil(sortedMl.length * 0.95) - 1);
      const mlAvg = avg(mlTimes);
      const mlP95 = sortedMl[p95Idx];
      const httpAvg = avg(httpTimes);

      $("bench-ml-avg").textContent = `${mlAvg.toFixed(2)} ms`;
      $("bench-ml-p95").textContent = `${mlP95.toFixed(2)} ms`;
      $("bench-http-avg").textContent = `${httpAvg.toFixed(2)} ms`;
      const ok = mlP95 < 250.0;
      $("bench-rnf-status").textContent = ok ? "CUMPLE (< 250 ms)" : "REVISAR";

      const xIdx = mlTimes.map((_, i) => `#${i + 1}`);
      Plotly.newPlot(
        "chart-benchmark",
        [
          {
            name: "Motor ML CPU (100 máq.)",
            type: "bar",
            x: xIdx,
            y: mlTimes,
            marker: { color: "#0f3d6e" },
          },
          {
            name: "Total HTTP (ida y vuelta)",
            type: "scatter",
            mode: "lines+markers",
            x: xIdx,
            y: httpTimes,
            line: { color: "#d97706", width: 2 },
          },
        ],
        {
          font: BASE_FONT,
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "#ffffff",
          margin: { l: 46, r: 16, t: 28, b: 32 },
          legend: { orientation: "h", y: 1.18, x: 0.5, xanchor: "center" },
          yaxis: {
            title: { text: "Milisegundos (ms)", font: { size: 11 } },
            gridcolor: "#e2e8f0",
            rangemode: "tozero",
          },
        },
        PLOTLY_CONFIG
      );
      showToast(`Benchmark completado (${runs} iteraciones): media motor ${mlAvg.toFixed(2)} ms.`);
    } catch (err) {
      showToast(`Error en benchmark: ${err.message}`, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Ejecutar benchmark";
    }
  }

  function buildSamplePredictPayload(kind) {
    if (kind === "critical" && state.fleetData) {
      const m = state.fleetData.machines.find((x) => x.status === "ROJO") || state.fleetData.machines[0];
      return {
        features: {
          volt: m.volt,
          rotate: m.rotate,
          pressure: m.pressure,
          vibration: m.vibration,
          age: m.age,
          volt_mean_3h: m.volt,
          volt_mean_12h: m.volt,
          volt_mean_24h: m.volt,
          rotate_mean_3h: m.rotate,
          rotate_mean_12h: m.rotate,
          rotate_mean_24h: m.rotate,
          pressure_mean_3h: m.pressure,
          pressure_mean_12h: m.pressure,
          pressure_mean_24h: m.pressure,
          vibration_mean_3h: m.vibration,
          vibration_mean_12h: m.vibration,
          vibration_mean_24h: m.vibration,
          hours_since_maint_comp1: m.hours_since_maint_comp1,
          hours_since_maint_comp2: m.hours_since_maint_comp2,
          hours_since_maint_comp3: m.hours_since_maint_comp3,
          hours_since_maint_comp4: m.hours_since_maint_comp4,
          error1_count_24h: 1,
          [`model_${m.model}`]: 1.0,
        },
        threshold: state.threshold,
        amber_threshold: state.amberThreshold,
      };
    }

    if (kind === "normal" && state.fleetData) {
      const m = [...state.fleetData.machines].reverse().find((x) => x.status === "VERDE") || state.fleetData.machines[state.fleetData.machines.length - 1];
      return {
        features: {
          volt: m.volt,
          rotate: m.rotate,
          pressure: m.pressure,
          vibration: m.vibration,
          age: m.age,
          hours_since_maint_comp1: m.hours_since_maint_comp1,
          hours_since_maint_comp2: m.hours_since_maint_comp2,
          hours_since_maint_comp3: m.hours_since_maint_comp3,
          hours_since_maint_comp4: m.hours_since_maint_comp4,
          [`model_${m.model}`]: 1.0,
        },
        threshold: state.threshold,
        amber_threshold: state.amberThreshold,
      };
    }

    return {
      features: {
        volt: 170.5,
        rotate: 445.0,
        pressure: 102.0,
        vibration: 41.0,
        age: 12.0,
        hours_since_maint_comp2: 950.0,
        model_model3: 1.0,
      },
      threshold: state.threshold,
      amber_threshold: state.amberThreshold,
    };
  }

  function ensurePredictPayloadInitialized() {
    const editor = $("predict-json-input");
    if (!editor.value.trim()) {
      editor.value = JSON.stringify(buildSamplePredictPayload("minimal"), null, 2);
    }
  }

  async function sendPredictRequest() {
    const editor = $("predict-json-input");
    let parsed;
    try {
      parsed = JSON.parse(editor.value);
    } catch (err) {
      showToast(`JSON inválido: ${err.message}`, true);
      return;
    }

    try {
      const res = await apiPost("/api/v1/predict", parsed);
      $("pred-out-prob").textContent = fmtPct(res.prob_failure_48h, 2);
      const stEl = $("pred-out-status");
      stEl.className = `status-badge status-${res.status}`;
      stEl.textContent = res.status === "AMBAR" ? "ÁMBAR" : res.status;
      $("pred-out-comp").textContent = `${res.top_component} · ${res.latency_ms.toFixed(2)} ms`;
      $("predict-json-output").textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      $("predict-json-output").textContent = `Error: ${err.message}`;
      showToast(`Error en POST /api/v1/predict: ${err.message}`, true);
    }
  }

  // -------------------- Inicialización y Eventos --------------------
  function populateHourSelect() {
    const sel = $("custom-hour-select");
    sel.innerHTML = Array.from({ length: 24 }, (_, h) => {
      const hh = String(h).padStart(2, "0");
      return `<option value="${hh}">${hh}:00</option>`;
    }).join("");
    sel.value = "18";
  }

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.addEventListener("click", () => switchView(tab.dataset.view));
    });

    // Featured timestamp
    $("featured-ts-select").addEventListener("change", async (e) => {
      state.timestamp = e.target.value;
      state.selectedMachineId = null;
      await loadFleetView();
      if (state.activeView === "vista-2") loadMachineDetailView(state.selectedMachineId);
      if (state.activeView === "vista-3") loadEconomicAndShiftView();
    });

    // Custom timestamp
    $("apply-custom-ts-btn").addEventListener("click", async () => {
      const d = $("custom-date-input").value;
      const h = $("custom-hour-select").value;
      if (!d) return;
      const candidate = `${d} ${h}:00:00`;
      if (candidate < "2015-10-18 16:00:00" || candidate > "2015-12-30 06:00:00") {
        showToast("El rango válido de test es del 18/10/2015 16:00 al 30/12/2015 06:00.", true);
        return;
      }
      state.timestamp = candidate;
      state.selectedMachineId = null;
      await loadFleetView();
    });

    // Threshold presets
    document.querySelectorAll(".preset-btn[data-threshold]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        syncThresholdControls(Number(btn.dataset.threshold));
        await loadFleetView();
      });
    });

    // Threshold slider (debounced)
    let tauTimer = null;
    $("threshold-slider").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      $("threshold-display").textContent = val.toFixed(3);
      const modeEl = $("header-mode-label");
      if (modeEl) modeEl.textContent = modeLabelForThreshold(val);
      clearTimeout(tauTimer);
      tauTimer = setTimeout(async () => {
        syncThresholdControls(val);
        await loadFleetView();
      }, 150);
    });

    // Fleet table filters
    document.querySelectorAll(".fleet-filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.fleetFilter = btn.dataset.filter;
        document.querySelectorAll(".fleet-filter-btn").forEach((b) => {
          const active = b === btn;
          b.className = active
            ? "fleet-filter-btn px-2.5 py-1 rounded-md bg-white text-[#0f3d6e] shadow-sm"
            : "fleet-filter-btn px-2.5 py-1 rounded-md text-slate-600";
        });
        renderFleetTable();
      });
    });

    $("fleet-search-input").addEventListener("input", (e) => {
      state.fleetSearch = e.target.value;
      renderFleetTable();
    });

    // Machine selector (Vista 2)
    $("machine-select").addEventListener("change", (e) => {
      loadMachineDetailView(Number(e.target.value));
    });

    // Counterfactual controls
    let cfTimer = null;
    const scheduleCf = () => {
      clearTimeout(cfTimer);
      cfTimer = setTimeout(() => runCounterfactualSimulation(), 140);
    };

    document.querySelectorAll(".cf-comp-cb").forEach((cb) => cb.addEventListener("change", scheduleCf));
    $("cf-clear-errors").addEventListener("change", scheduleCf);
    document.querySelectorAll(".cf-sensor-slider").forEach((sl) => {
      sl.addEventListener("input", () => {
        const v = Number(sl.value);
        $(`cf-val-${sl.dataset.sensor}`).textContent = `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
        scheduleCf();
      });
    });

    $("cf-simulate-btn").addEventListener("click", () => runCounterfactualSimulation());
    $("cf-apply-auto-btn").addEventListener("click", () => applyAutoCounterfactual());
    $("cf-reset-btn").addEventListener("click", () => {
      resetCounterfactualControls(state.machineDetail);
      runCounterfactualSimulation();
    });

    // Vista 3 sliders & presets
    let optTimer = null;
    const scheduleOpt = () => {
      clearTimeout(optTimer);
      optTimer = setTimeout(() => loadEconomicAndShiftView(), 160);
    };

    const updateCostLabels = () => {
      $("shift-k-display").textContent = String(state.maxTechnicians);
      $("cost-fn-display").textContent = String(state.costFn);
      $("cost-fp-display").textContent = String(state.costFp);
      $("cost-ratio-display").textContent = `${(state.costFn / state.costFp).toFixed(0)}:1`;
    };

    $("shift-k-slider").addEventListener("input", (e) => {
      state.maxTechnicians = Number(e.target.value);
      updateCostLabels();
      scheduleOpt();
    });
    $("cost-fn-slider").addEventListener("input", (e) => {
      state.costFn = Number(e.target.value);
      updateCostLabels();
      scheduleOpt();
    });
    $("cost-fp-slider").addEventListener("input", (e) => {
      state.costFp = Number(e.target.value);
      updateCostLabels();
      scheduleOpt();
    });

    document.querySelectorAll(".cost-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".cost-preset-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.costFn = Number(btn.dataset.fn);
        state.costFp = Number(btn.dataset.fp);
        $("cost-fn-slider").value = String(state.costFn);
        $("cost-fp-slider").value = String(state.costFp);
        syncThresholdControls(Number(btn.dataset.tau));
        updateCostLabels();
        loadEconomicAndShiftView();
        loadFleetView();
      });
    });

    $("run-opt-btn").addEventListener("click", () => loadEconomicAndShiftView());

    // Vista 4 actions
    $("run-bench-btn").addEventListener("click", () => runLatencyBenchmark());
    $("predict-load-critical-btn").addEventListener("click", () => {
      $("predict-json-input").value = JSON.stringify(buildSamplePredictPayload("critical"), null, 2);
    });
    $("predict-load-normal-btn").addEventListener("click", () => {
      $("predict-json-input").value = JSON.stringify(buildSamplePredictPayload("normal"), null, 2);
    });
    $("predict-load-minimal-btn").addEventListener("click", () => {
      $("predict-json-input").value = JSON.stringify(buildSamplePredictPayload("minimal"), null, 2);
    });
    $("predict-send-btn").addEventListener("click", () => sendPredictRequest());

    document.querySelectorAll(".shap-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.shapMode = btn.dataset.shapMode || "component";
        if (state.machineDetail) {
          renderShapChart(state.machineDetail);
        }
      });
    });

    window.addEventListener("resize", () => resizeVisiblePlots());
  }

  async function init() {
    populateHourSelect();
    bindEvents();

    try {
      const [health, meta] = await Promise.all([
        apiGet("/api/v1/health"),
        apiGet("/api/v1/metadata"),
      ]);
      state.metadata = meta;
      state.timestamp = meta.default_timestamp || "2015-11-26 18:00:00";
      state.threshold = Number(meta.threshold_default_economic ?? 0.989);
      state.amberThreshold = Number(meta.threshold_amber ?? 0.50);

      if (health.status === "ok") {
        $("header-health-pill").innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-600"></span><span>API operativa · ${health.feature_count} vars</span>`;
      }

      const featuredSel = $("featured-ts-select");
      if (meta.featured_timestamps && meta.featured_timestamps.length > 0) {
        featuredSel.innerHTML = meta.featured_timestamps
          .map((item) => `<option value="${item.timestamp}">${item.label}</option>`)
          .join("");
      }

      if (meta.binary_metrics && meta.multiclass_metrics) {
        $("footer-metrics-summary").textContent =
          `F2 binario: ${meta.binary_metrics.F2_Score.toFixed(4)} · AUC-PR: ${meta.binary_metrics.AUC_PR.toFixed(4)} · F2 Macro comp: ${meta.multiclass_metrics.F2_Macro.toFixed(4)} · τ*=0.989 (-91.87% coste)`;
      }

      syncThresholdControls(state.threshold);
      await loadFleetView();
      ensurePredictPayloadInitialized();

      const hashView = window.location.hash.replace("#", "");
      if (["vista-1", "vista-2", "vista-3", "vista-4"].includes(hashView)) {
        switchView(hashView, false);
      }
    } catch (err) {
      $("header-health-pill").className =
        "inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-red-50 text-red-800 border border-red-200 font-semibold";
      $("header-health-pill").innerHTML = `<span class="w-2 h-2 rounded-full bg-red-600"></span><span>Sin conexión con API</span>`;
      showToast(`Error al inicializar el cuadro de mando: ${err.message}`, true);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
