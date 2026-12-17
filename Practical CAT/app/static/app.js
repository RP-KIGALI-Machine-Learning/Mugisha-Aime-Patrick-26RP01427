const FEATURE_META = {
  q1: {
    Age: { label: "Age (years)", step: 1, min: 15, max: 100 },
    MonthlyIncome_RWF: { label: "Monthly Income (RWF)", step: 5000, min: 0, max: 5000000 },
    VisitsPerMonth: { label: "Visits Per Month", step: 1, min: 0, max: 60 },
    AvgBasket_RWF: { label: "Average Basket (RWF)", step: 500, min: 0, max: 500000 },
    MoMoPayment_Percent: { label: "MoMo Payment (%)", step: 1, min: 0, max: 100 },
    Distance_km: { label: "Distance from Store (km)", step: 0.1, min: 0, max: 100 },
    Membership_Months: { label: "Membership Tenure (months)", step: 1, min: 0, max: 240 },
  },
  q2: {
    CropCover_Percent: { label: "Crop Cover (%)", step: 1, min: 0, max: 100 },
    PlantDensity_Index: { label: "Plant Density Index", step: 1, min: 0, max: 300 },
    AntiErosion: { label: "Anti-Erosion Practice", type: "binary" },
    Agroforestry: { label: "Agroforestry Practice", type: "binary" },
    LandConsolidation: { label: "Land Consolidation", type: "binary" },
  },
};

const state = {
  models: null,
  activeModel: "q1",
  activeMode: "single",
  lastPrediction: null,
  batchCsvContent: "",
  batchFilename: "segmented.csv",
};

const el = (id) => document.getElementById(id);

async function init() {
  const res = await fetch("/api/models/info");
  if (!res.ok) {
    throw new Error("Failed to load model metadata");
  }
  state.models = await res.json();
  bindNavigation();
  renderActiveModel();
  // Auto-run prediction with first preset so the dashboard opens alive
  const firstPreset = state.models[state.activeModel].presets[0];
  if (firstPreset) {
    applyPreset(firstPreset.values);
    await submitPrediction();
  }
}

function bindNavigation() {
  document.querySelectorAll("[data-model]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.getAttribute("data-model");
      if (target === state.activeModel) return;
      state.activeModel = target;
      document.querySelectorAll("[data-model]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-model") === target);
      });
      state.lastPrediction = null;
      el("batch-results").classList.add("hidden");
      el("batch-error").classList.add("hidden");
      renderActiveModel();
      const firstPreset = state.models[state.activeModel].presets[0];
      if (firstPreset) {
        applyPreset(firstPreset.values);
        await submitPrediction();
      }
    });
  });

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-mode");
      state.activeMode = mode;
      document.querySelectorAll("[data-mode]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-mode") === mode);
      });
      el("panel-single").classList.toggle("hidden", mode !== "single");
      el("panel-batch").classList.toggle("hidden", mode !== "batch");
      el("panel-segments").classList.toggle("hidden", mode !== "segments");
    });
  });

  el("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitPrediction();
  });

  el("batch-file").addEventListener("change", (e) => {
    const file = e.target.files[0];
    el("batch-file-label").textContent = file
      ? `Selected: ${file.name}`
      : "Choose a .csv file to upload";
  });

  el("batch-submit").addEventListener("click", runBatchScoring);
  el("batch-download").addEventListener("click", downloadBatchCsv);
}

function renderActiveModel() {
  const model = state.models[state.activeModel];
  el("model-badge").textContent = state.activeModel === "q1" ? "Question 1" : "Question 2";
  el("model-title").textContent = model.title;
  el("model-subtitle").textContent = model.subtitle;

  const m = model.metrics;
  const pcaTotal = ((m.pca_variance_explained[0] + m.pca_variance_explained[1]) * 100).toFixed(1);
  el("metrics-strip").innerHTML = `
    <div class="metric-chip"><span class="m-val">${m.n_samples}</span><span class="m-lbl">Samples</span></div>
    <div class="metric-chip"><span class="m-val">k = ${m.n_clusters}</span><span class="m-lbl">Clusters</span></div>
    <div class="metric-chip"><span class="m-val">${m.silhouette_score.toFixed(3)}</span><span class="m-lbl">Silhouette</span></div>
    <div class="metric-chip"><span class="m-val">${m.ari_vs_hierarchical.toFixed(3)}</span><span class="m-lbl">ARI vs HC</span></div>
    <div class="metric-chip"><span class="m-val">${pcaTotal}%</span><span class="m-lbl">2D PCA Var</span></div>
  `;

  el("batch-required-cols").textContent = `Required columns: ${model.features.join(", ")}`;
  renderPresets(model);
  renderForm(model);
  renderSegmentsOverview(model);
  renderPcaPlot(model, state.lastPrediction);
}

function renderPresets(model) {
  const row = el("presets-row");
  row.innerHTML = "";
  model.presets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.textContent = preset.label;
    btn.addEventListener("click", async () => {
      applyPreset(preset.values);
      await submitPrediction();
    });
    row.appendChild(btn);
  });
}

function renderForm(model) {
  const form = el("predict-form");
  form.innerHTML = "";
  const metaMap = FEATURE_META[state.activeModel];

  model.features.forEach((feat) => {
    const meta = metaMap[feat] || { label: feat, step: "any" };
    const range = model.feature_ranges[feat];
    const group = document.createElement("div");
    group.className = "field-group";

    if (meta.type === "binary") {
      group.innerHTML = `
        <div class="field-label-row">
          <span>${meta.label}</span>
          <span class="field-hint">0 = No, 1 = Yes</span>
        </div>
        <input type="hidden" name="${feat}" value="0" />
        <div class="toggle-group" data-toggle-for="${feat}">
          <button type="button" class="toggle-opt active" data-val="0">No (0)</button>
          <button type="button" class="toggle-opt" data-val="1">Yes (1)</button>
        </div>
      `;
      const hidden = group.querySelector(`input[name="${feat}"]`);
      group.querySelectorAll(".toggle-opt").forEach((opt) => {
        opt.addEventListener("click", () => {
          hidden.value = opt.getAttribute("data-val");
          group.querySelectorAll(".toggle-opt").forEach((o) =>
            o.classList.toggle("active", o === opt)
          );
        });
      });
    } else {
      group.innerHTML = `
        <label class="field-label-row" for="input-${feat}">
          <span>${meta.label}</span>
          <span class="field-hint">Dataset: ${Math.round(range.min)} – ${Math.round(range.max)}</span>
        </label>
        <input
          id="input-${feat}"
          name="${feat}"
          type="number"
          step="${meta.step}"
          min="${meta.min}"
          max="${meta.max}"
          value="${Math.round(range.median * 10) / 10}"
          required
        />
      `;
    }
    form.appendChild(group);
  });
}

function applyPreset(values) {
  const form = el("predict-form");
  Object.entries(values).forEach(([key, val]) => {
    const input = form.querySelector(`[name="${key}"]`);
    if (!input) return;
    input.value = val;
    const toggleWrap = form.querySelector(`[data-toggle-for="${key}"]`);
    if (toggleWrap) {
      toggleWrap.querySelectorAll(".toggle-opt").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-val") === String(val));
      });
    }
  });
}

async function submitPrediction() {
  const form = el("predict-form");
  const errEl = el("form-error");
  const btn = el("predict-btn");
  errEl.classList.add("hidden");

  const payload = {};
  const model = state.models[state.activeModel];
  const metaMap = FEATURE_META[state.activeModel];
  for (const feat of model.features) {
    const raw = form.querySelector(`[name="${feat}"]`).value;
    const num = Number(raw);
    if (Number.isNaN(num)) {
      errEl.textContent = `Please enter a valid number for ${feat}.`;
      errEl.classList.remove("hidden");
      return;
    }
    payload[feat] = metaMap[feat]?.type === "binary" ? parseInt(raw, 10) : num;
  }

  btn.disabled = true;
  btn.textContent = "Predicting...";
  try {
    const res = await fetch(`/api/predict/${state.activeModel}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed");
    }
    state.lastPrediction = data;
    renderPredictionResult(data);
    renderPcaPlot(model, data);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict Segment";
  }
}

function renderPredictionResult(pred) {
  const card = el("result-card");
  card.style.borderLeftColor = pred.color;
  el("res-segment").textContent = pred.segment_name;
  el("res-cluster").textContent = `Cluster ${pred.cluster}`;
  el("res-cluster").style.backgroundColor = `${pred.color}18`;
  el("res-cluster").style.color = pred.color;
  el("res-summary").textContent = pred.summary;
  el("res-action").textContent = pred.recommended_action;
  el("res-confidence").textContent = `Top match: ${pred.confidence_percent}%`;
  el("pca-coords-label").textContent = `Your point: PC1=${pred.pca.pc1.toFixed(2)}, PC2=${pred.pca.pc2.toFixed(2)}`;

  const bars = el("affinity-bars");
  bars.innerHTML = pred.cluster_breakdown
    .map(
      (b) => `
      <div class="aff-row">
        <div class="aff-meta">
          <span><strong>C${b.cluster}:</strong> ${b.segment_name}</span>
          <span>${b.affinity_percent}% (dist ${b.distance.toFixed(2)})</span>
        </div>
        <div class="aff-track">
          <div class="aff-fill" style="width:${b.affinity_percent}%; background:${b.color};"></div>
        </div>
      </div>
    `
    )
    .join("");
}

function renderPcaPlot(model, prediction) {
  const svg = el("pca-svg");
  const W = 600;
  const H = 380;
  const pad = 42;

  const pts = model.reference_points;
  const xs = pts.map((p) => p.pc1);
  const ys = pts.map((p) => p.pc2);
  if (prediction) {
    xs.push(prediction.pca.pc1);
    ys.push(prediction.pca.pc2);
  }

  const minX = Math.min(...xs) - 0.5;
  const maxX = Math.max(...xs) + 0.5;
  const minY = Math.min(...ys) - 0.5;
  const maxY = Math.max(...ys) + 0.5;

  const sx = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - minY) / (maxY - minY || 1)) * (H - 2 * pad);

  const colorByCluster = {};
  model.segments.forEach((s) => {
    colorByCluster[s.cluster] = s.color;
  });

  const parts = [];
  // Grid axes at 0
  if (minX < 0 && maxX > 0) {
    const x0 = sx(0);
    parts.push(`<line x1="${x0}" y1="${pad}" x2="${x0}" y2="${H - pad}" stroke="#cbd5e1" stroke-dasharray="4 4"/>`);
  }
  if (minY < 0 && maxY > 0) {
    const y0 = sy(0);
    parts.push(`<line x1="${pad}" y1="${y0}" x2="${W - pad}" y2="${y0}" stroke="#cbd5e1" stroke-dasharray="4 4"/>`);
  }
  parts.push(`<rect x="${pad}" y="${pad}" width="${W - 2 * pad}" height="${H - 2 * pad}" fill="none" stroke="#cbd5e1"/>`);

  // Reference scatter points
  pts.forEach((p) => {
    const cx = sx(p.pc1).toFixed(1);
    const cy = sy(p.pc2).toFixed(1);
    const col = colorByCluster[p.cluster] || "#64748b";
    parts.push(`<circle cx="${cx}" cy="${cy}" r="3.4" fill="${col}" fill-opacity="0.58"><title>${p.segment} (ID: ${p.id})</title></circle>`);
  });

  // Cluster centroids
  model.centroids_2d.forEach((c) => {
    const cx = sx(c.pc1);
    const cy = sy(c.pc2);
    const col = colorByCluster[c.cluster] || "#0f172a";
    parts.push(`<rect x="${(cx - 5).toFixed(1)}" y="${(cy - 5).toFixed(1)}" width="10" height="10" fill="${col}" stroke="#ffffff" stroke-width="1.8" transform="rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})"><title>Centroid C${c.cluster}: ${c.segment}</title></rect>`);
  });

  // Predicted point highlight
  if (prediction) {
    const px = sx(prediction.pca.pc1).toFixed(1);
    const py = sy(prediction.pca.pc2).toFixed(1);
    parts.push(`<circle cx="${px}" cy="${py}" r="14" fill="${prediction.color}" fill-opacity="0.18" stroke="${prediction.color}" stroke-width="2"/>`);
    parts.push(`<circle cx="${px}" cy="${py}" r="6.5" fill="${prediction.color}" stroke="#ffffff" stroke-width="2.2"><title>New Prediction: ${prediction.segment_name}</title></circle>`);
    parts.push(`<text x="${px}" y="${Math.max(24, Number(py) - 18)}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">You</text>`);
  }

  // Axis labels
  const v1 = (model.metrics.pca_variance_explained[0] * 100).toFixed(1);
  const v2 = (model.metrics.pca_variance_explained[1] * 100).toFixed(1);
  parts.push(`<text x="${W / 2}" y="${H - 12}" text-anchor="middle" font-size="12" fill="#475569">PC1 (${v1}% variance)</text>`);
  parts.push(`<text x="15" y="${H / 2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 15 ${H / 2})">PC2 (${v2}% variance)</text>`);

  svg.innerHTML = parts.join("");

  const legend = el("pca-legend");
  legend.innerHTML =
    model.segments
      .map(
        (s) => `
      <span class="legend-item">
        <span class="legend-dot" style="background:${s.color};"></span>
        <span>C${s.cluster}: ${s.name}</span>
      </span>`
      )
      .join("") +
    `<span class="legend-item"><span class="legend-dot" style="border:2px solid #0f172a; background:#fff;"></span><span>Diamonds = Centroids | Ring = New Input</span></span>`;
}

function renderSegmentsOverview(model) {
  const grid = el("segments-grid");
  grid.innerHTML = model.segments
    .map((s) => {
      const centroidItems = Object.entries(s.centroid_raw)
        .map(([k, v]) => `<div><span class="muted">${k}:</span> <strong>${v}</strong></div>`)
        .join("");
      return `
        <article class="segment-card" style="border-top: 4px solid ${s.color};">
          <div class="result-top">
            <h4>${s.name}</h4>
            <span class="cluster-pill" style="background:${s.color}18; color:${s.color};">C${s.cluster} · n=${s.size}</span>
          </div>
          <p class="muted small" style="margin:0;">${s.summary}</p>
          <div class="action-box">
            <strong>Recommended Action</strong>
            <p>${s.action}</p>
          </div>
          <div class="centroid-list">${centroidItems}</div>
        </article>
      `;
    })
    .join("");
}

async function runBatchScoring() {
  const fileInput = el("batch-file");
  const errEl = el("batch-error");
  const btn = el("batch-submit");
  errEl.classList.add("hidden");

  if (!fileInput.files.length) {
    errEl.textContent = "Please choose a .csv file first.";
    errEl.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  btn.disabled = true;
  btn.textContent = "Scoring CSV...";
  try {
    const res = await fetch(`/api/predict/${state.activeModel}/batch`, {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Batch scoring failed");
    }

    state.batchCsvContent = data.csv_content;
    state.batchFilename = data.filename.replace(/\.csv$/i, "_segmented.csv");

    el("batch-summary-title").textContent = `Scored ${data.total_rows} rows from ${data.filename}`;
    el("batch-summary-cards").innerHTML = data.segment_summary
      .map(
        (s) => `
        <div class="batch-stat" style="border-left: 4px solid ${s.color};">
          <div class="small muted">Cluster ${s.cluster}</div>
          <strong>${s.segment_name}</strong>
          <div style="margin-top:4px; font-size:1.1rem; font-weight:800;">${s.count} (${s.percent}%)</div>
        </div>
      `
      )
      .join("");

    const preview = data.preview || [];
    const table = el("batch-preview-table");
    if (preview.length > 0) {
      const cols = Object.keys(preview[0]);
      table.innerHTML = `
        <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>
          ${preview
            .map((row) => `<tr>${cols.map((c) => `<td>${row[c]}</td>`).join("")}</tr>`)
            .join("")}
        </tbody>
      `;
    } else {
      table.innerHTML = "";
    }
    el("batch-results").classList.remove("hidden");
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Batch Segmentation";
  }
}

function downloadBatchCsv() {
  if (!state.batchCsvContent) return;
  const blob = new Blob([state.batchCsvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = state.batchFilename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

init().catch((err) => {
  el("model-title").textContent = "Failed to initialize portal";
  el("model-subtitle").textContent = err.message;
});
