(() => {
  const DAMAGE_COLORS = {
    "No Damage": "#16a34a",
    "Minor Damage": "#eab308",
    "Major Damage": "#f97316",
    "Destroyed": "#dc2626",
  };

  const state = {
    assessments: [],
    current: null,
    samples: [],
    map: null,
    polygonLayerGroup: null,
    buildingLayersById: {},
    damageChart: null,
    zoneChart: null,
    mapBounds: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isError = false) {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${isError ? "toast-error" : ""}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const data = await resp.json();
        if (data.detail) detail = data.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function damageBadgeClass(dmg) {
    if (dmg === "Destroyed") return "badge-destroyed";
    if (dmg === "Major Damage") return "badge-major";
    if (dmg === "Minor Damage") return "badge-minor";
    return "badge-none";
  }

  function priorityBadgeClass(tier) {
    if (tier.startsWith("P1")) return "badge-p1";
    if (tier.startsWith("P2")) return "badge-p2";
    if (tier.startsWith("P3")) return "badge-p3";
    return "badge-p4";
  }

  function formatDate(iso) {
    try {
      return new Date(iso).toLocaleString();
    } catch (_) {
      return iso;
    }
  }

  function initMap() {
    if (typeof L === "undefined" || state.map) return;

    const osmLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 20,
      attribution: "&copy; OpenStreetMap contributors",
    });

    const esriSat = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      {
        maxZoom: 20,
        attribution: "Tiles &copy; Esri",
      }
    );

    state.map = L.map("gis-map", {
      center: [37.7749, -122.4194],
      zoom: 16,
      layers: [osmLayer],
    });

    L.control
      .layers(
        {
          "Street Map (OSM)": osmLayer,
          "Satellite Imagery (Esri)": esriSat,
        },
        null,
        { position: "topright" }
      )
      .addTo(state.map);

    state.polygonLayerGroup = L.layerGroup().addTo(state.map);
  }

  function updateModelBanner(healthOrAssessment) {
    const badge = $("model-badge");
    const badgeText = $("model-badge-text");
    const banner = $("disclaimer-banner");
    const bannerText = $("disclaimer-text");
    const footerStatus = $("footer-model-status");

    const isTrained = Boolean(healthOrAssessment.is_trained_model);
    const modelName = healthOrAssessment.model_name || "SiteScan CV Engine";
    const disclaimer = healthOrAssessment.model_disclaimer || "";

    if (isTrained) {
      badge.className = "model-badge model-badge-trained";
      badgeText.textContent = "Trained ONNX Model Active";
      banner.classList.add("hidden");
    } else {
      badge.className = "model-badge model-badge-demo";
      badgeText.textContent = "Demo Calibration Mode (CV Features)";
      bannerText.textContent = disclaimer;
      banner.classList.remove("hidden");
    }
    footerStatus.textContent = `Engine: ${modelName}`;
  }

  function renderAssessmentSwitcher() {
    const select = $("assessment-select");
    select.innerHTML = "";
    if (!state.assessments.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No saved assessments";
      select.appendChild(opt);
      $("btn-delete-assessment").disabled = true;
      return;
    }

    $("btn-delete-assessment").disabled = false;
    state.assessments.forEach((a) => {
      const opt = document.createElement("option");
      opt.value = a.id;
      opt.textContent = `${a.name} (${a.total_buildings} bldgs)`;
      if (state.current && state.current.id === a.id) {
        opt.selected = true;
      }
      select.appendChild(opt);
    });
  }

  function renderSamples() {
    const list = $("samples-list");
    list.innerHTML = "";
    state.samples.forEach((s) => {
      const card = document.createElement("div");
      card.className = "sample-item";
      card.innerHTML = `
        <div class="sample-thumbs">
          <img src="${s.pre_url}" alt="Pre sample" />
          <img src="${s.post_url}" alt="Post sample" />
        </div>
        <div class="sample-info">
          <div class="sample-title">${escapeHtml(s.name)}</div>
          <div class="sample-desc">${escapeHtml(s.disaster_type)} &middot; ${escapeHtml(s.location_name)}</div>
        </div>
        <button class="btn btn-primary btn-sm" data-sample-id="${escapeHtml(s.id)}" type="button">
          Analyze
        </button>
      `;
      card.querySelector("button").addEventListener("click", (e) => runSampleAssessment(s.id, e.currentTarget));
      list.appendChild(card);
    });
  }

  function renderCharts(a) {
    if (typeof Chart === "undefined") return;

    const distCtx = $("chart-damage-dist").getContext("2d");
    if (state.damageChart) state.damageChart.destroy();
    state.damageChart = new Chart(distCtx, {
      type: "doughnut",
      data: {
        labels: ["No Damage", "Minor Damage", "Major Damage", "Destroyed"],
        datasets: [
          {
            data: [
              a.no_damage_count,
              a.minor_damage_count,
              a.major_damage_count,
              a.destroyed_count,
            ],
            backgroundColor: ["#16a34a", "#eab308", "#f97316", "#dc2626"],
            borderWidth: 2,
            borderColor: "#ffffff",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 11 } } },
        },
      },
    });

    const zones = a.summary?.zone_breakdown || [];
    const zoneCtx = $("chart-zone-dist").getContext("2d");
    if (state.zoneChart) state.zoneChart.destroy();
    state.zoneChart = new Chart(zoneCtx, {
      type: "bar",
      data: {
        labels: zones.map((z) => z.zone),
        datasets: [
          {
            label: "Destroyed",
            data: zones.map((z) => z.destroyed),
            backgroundColor: "#dc2626",
          },
          {
            label: "Major",
            data: zones.map((z) => z.major),
            backgroundColor: "#f97316",
          },
          {
            label: "Minor",
            data: zones.map((z) => z.minor),
            backgroundColor: "#eab308",
          },
          {
            label: "No Damage",
            data: zones.map((z) => z.no_damage),
            backgroundColor: "#16a34a",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true },
          y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } },
        },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 11, font: { size: 11 } } },
        },
      },
    });
  }

  function renderZones(a) {
    const list = $("zone-priority-list");
    const zones = a.summary?.zone_breakdown || [];
    list.innerHTML = "";
    if (!zones.length) {
      list.innerHTML = `<p class="muted small">No zone statistics available.</p>`;
      return;
    }

    zones.forEach((z, idx) => {
      const el = document.createElement("div");
      el.className = "zone-row";
      el.innerHTML = `
        <div class="zone-row-top">
          <span>#${idx + 1} ${escapeHtml(z.zone)}</span>
          <span>Avg Priority: ${z.avg_priority}</span>
        </div>
        <div class="zone-row-sub">
          ${z.affected}/${z.total} affected &middot;
          <strong style="color:#dc2626">${z.destroyed} Destroyed</strong>,
          <strong style="color:#ea580c">${z.major} Major</strong>,
          ${z.minor} Minor
        </div>
      `;
      list.appendChild(el);
    });
  }

  function renderMapLayers(a) {
    initMap();
    if (!state.map || !state.polygonLayerGroup) return;

    state.polygonLayerGroup.clearLayers();
    state.buildingLayersById = {};

    const filterDmg = $("map-filter-damage").value;
    const buildings = (a.buildings || []).filter(
      (b) => filterDmg === "ALL" || b.damage_class === filterDmg
    );

    const boundsCoords = [];

    buildings.forEach((b) => {
      const color = DAMAGE_COLORS[b.damage_class] || "#2563eb";
      const latlngs = b.geo_polygon.map((pt) => [pt[0], pt[1]]);
      boundsCoords.push(...latlngs);

      const poly = L.polygon(latlngs, {
        color,
        weight: 2,
        opacity: 0.95,
        fillColor: color,
        fillOpacity: 0.45,
      });

      const confPct = Math.round(b.confidence * 100);
      const popupHtml = `
        <div style="min-width:220px;font-family:Inter,sans-serif;">
          <div style="font-weight:800;font-size:14px;color:#0c2d57;margin-bottom:4px;">
            ${escapeHtml(b.building_code)} &middot; ${escapeHtml(b.zone_name)}
          </div>
          <div style="margin-bottom:6px;">
            <span style="display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:700;background:${color};color:#fff;">
              ${escapeHtml(b.damage_class)} (${confPct}% conf.)
            </span>
          </div>
          <div style="font-size:12px;line-height:1.45;color:#334155;">
            <div><strong>Priority:</strong> ${escapeHtml(b.priority_tier)} (Score ${b.priority_score})</div>
            <div><strong>Footprint:</strong> ${b.estimated_area_m2} m&sup2;</div>
            <div><strong>Triage:</strong> ${escapeHtml(b.triage_status)}</div>
            <div style="margin-top:5px;"><strong>Action:</strong> ${escapeHtml(b.recommended_action)}</div>
          </div>
        </div>
      `;
      poly.bindPopup(popupHtml);
      poly.addTo(state.polygonLayerGroup);
      state.buildingLayersById[b.id] = poly;
    });

    if (boundsCoords.length) {
      state.mapBounds = L.latLngBounds(boundsCoords);
      state.map.fitBounds(state.mapBounds, { padding: [26, 26] });
    } else {
      state.map.setView([a.center_lat, a.center_lon], 16);
    }
  }

  function focusBuildingOnMap(buildingId) {
    const layer = state.buildingLayersById[buildingId];
    if (!layer || !state.map) {
      showToast("Reset map filter to 'All Damage Classes' to view this building.", true);
      return;
    }
    state.map.fitBounds(layer.getBounds(), { maxZoom: 19, padding: [40, 40] });
    layer.openPopup();
    $("gis-map").scrollIntoView({ behavior: "smooth", block: "center" });
  }

  async function handleTriageChange(assessmentId, buildingId, newStatus) {
    try {
      const updated = await apiFetch(
        `/api/assessments/${assessmentId}/buildings/${buildingId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ triage_status: newStatus }),
        }
      );
      if (state.current && state.current.id === assessmentId) {
        const target = state.current.buildings.find((b) => b.id === buildingId);
        if (target) target.triage_status = updated.triage_status;
        renderMapLayers(state.current);
      }
      showToast(`Updated ${updated.building_code} status to "${updated.triage_status}"`);
    } catch (err) {
      showToast(`Failed to update triage status: ${err.message}`, true);
    }
  }

  function renderBuildingsTable(a) {
    const tbody = $("buildings-tbody");
    const q = $("filter-search").value.trim().toLowerCase();
    const dmgFilter = $("filter-damage").value;
    const triageFilter = $("filter-triage").value;

    const rows = (a.buildings || []).filter((b) => {
      if (dmgFilter !== "ALL" && b.damage_class !== dmgFilter) return false;
      if (triageFilter !== "ALL" && b.triage_status !== triageFilter) return false;
      if (q) {
        const hay = `${b.building_code} ${b.zone_name} ${b.damage_class} ${b.recommended_action}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    tbody.innerHTML = "";
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted" style="text-align:center;padding:24px;">No buildings match the current filter criteria.</td></tr>`;
      return;
    }

    const triageOptions = [
      "Pending Triage",
      "Team Dispatched",
      "Needs Structural Eval",
      "Cleared",
    ];

    rows.forEach((b) => {
      const tr = document.createElement("tr");
      const confPct = Math.round(b.confidence * 100);
      tr.innerHTML = `
        <td><strong>${escapeHtml(b.building_code)}</strong></td>
        <td>${escapeHtml(b.zone_name)}</td>
        <td><span class="badge ${damageBadgeClass(b.damage_class)}">${escapeHtml(b.damage_class)}</span></td>
        <td>
          <div class="conf-bar-wrap">
            <div class="conf-bar"><div class="conf-bar-fill" style="width:${confPct}%"></div></div>
            <span>${confPct}%</span>
          </div>
        </td>
        <td><span class="badge ${priorityBadgeClass(b.priority_tier)}">${escapeHtml(b.priority_tier)} (${b.priority_score})</span></td>
        <td>${b.estimated_area_m2}</td>
        <td>${escapeHtml(b.recommended_action)}</td>
        <td>
          <select class="select-input select-sm triage-select" aria-label="Triage status for ${escapeHtml(b.building_code)}">
            ${triageOptions
              .map(
                (opt) =>
                  `<option value="${opt}" ${b.triage_status === opt ? "selected" : ""}>${opt}</option>`
              )
              .join("")}
          </select>
        </td>
        <td>
          <button class="btn btn-outline btn-sm btn-locate" type="button">Locate</button>
        </td>
      `;

      tr.querySelector(".triage-select").addEventListener("change", (e) => {
        handleTriageChange(a.id, b.id, e.target.value);
      });
      tr.querySelector(".btn-locate").addEventListener("click", () => {
        focusBuildingOnMap(b.id);
      });

      tbody.appendChild(tr);
    });
  }

  function renderAssessment(a) {
    state.current = a;
    updateModelBanner(a);
    renderAssessmentSwitcher();

    $("ctx-disaster-pill").textContent = a.disaster_type;
    $("ctx-location").textContent = `${a.location_name} (${a.center_lat.toFixed(4)}, ${a.center_lon.toFixed(4)})`;
    $("ctx-timestamp").textContent = formatDate(a.created_at);
    $("ctx-title").textContent = a.name;
    $("ctx-response-brief").textContent = a.summary?.response_brief || "";

    $("kpi-total").textContent = a.total_buildings;
    $("kpi-area").textContent = `Alignment score: ${Math.round(a.alignment_score * 100)}%`;

    const affected = a.summary?.affected_buildings ?? 0;
    const affectedPct = a.summary?.affected_percentage ?? 0;
    $("kpi-affected").textContent = affected;
    $("kpi-affected-pct").textContent = `${affectedPct}% of detected buildings`;

    const p1p2 = (a.summary?.p1_critical_count ?? 0) + (a.summary?.p2_high_count ?? 0);
    $("kpi-priority-count").textContent = p1p2;
    $("kpi-top-zone").textContent = `Priority Zone: ${a.summary?.top_priority_zone || "N/A"}`;

    $("kpi-confidence").textContent = `${Math.round(a.mean_confidence * 100)}%`;
    $("kpi-model-short").textContent = a.is_trained_model ? "Trained ONNX" : "CV Demo Calibration";
    $("kpi-severity").textContent = a.overall_severity_score;

    const bust = `?t=${Date.now()}`;
    $("img-annotated").src = a.annotated_image_url + bust;
    $("img-heatmap").src = a.heatmap_image_url + bust;
    $("img-compare-pre").src = a.pre_image_url + bust;
    $("img-compare-post").src = a.post_image_url + bust;
    $("img-pre-sbs").src = a.pre_image_url + bust;
    $("img-post-sbs").src = a.post_image_url + bust;

    renderMapLayers(a);
    renderCharts(a);
    renderZones(a);
    renderBuildingsTable(a);
  }

  async function loadAssessments(selectId = null) {
    state.assessments = await apiFetch("/api/assessments");
    if (!state.assessments.length) {
      renderAssessmentSwitcher();
      $("ctx-title").textContent = "No Assessments Yet";
      $("ctx-response-brief").textContent = "Click '+ New Assessment' to upload imagery or run a sample disaster scenario.";
      $("upload-panel").classList.remove("hidden");
      return;
    }

    const targetId = selectId || state.assessments[0].id;
    const detail = await apiFetch(`/api/assessments/${targetId}`);
    renderAssessment(detail);
  }

  async function runSampleAssessment(sampleId, btnEl) {
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    btnEl.textContent = "Running...";
    try {
      const created = await apiFetch("/api/assess/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      });
      await loadAssessments(created.id);
      $("upload-panel").classList.add("hidden");
      showToast(`Assessment complete: ${created.total_buildings} buildings analyzed.`);
    } catch (err) {
      showToast(`Sample assessment failed: ${err.message}`, true);
    } finally {
      btnEl.disabled = false;
      btnEl.textContent = origText;
    }
  }

  function setupFilePreview(inputId, previewId) {
    $(inputId).addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      const img = $(previewId);
      if (!file) {
        img.classList.add("hidden");
        return;
      }
      img.src = URL.createObjectURL(file);
      img.classList.remove("hidden");
    });
  }

  function bindEvents() {
    $("btn-open-upload").addEventListener("click", () => {
      $("upload-panel").classList.toggle("hidden");
    });
    $("btn-close-upload").addEventListener("click", () => {
      $("upload-panel").classList.add("hidden");
    });
    $("btn-dismiss-disclaimer").addEventListener("click", () => {
      $("disclaimer-banner").classList.add("hidden");
    });

    setupFilePreview("input-pre-image", "preview-pre");
    setupFilePreview("input-post-image", "preview-post");

    $("assess-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("btn-submit-assess");
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Analyzing Imagery...";
      try {
        const fd = new FormData(e.target);
        const created = await apiFetch("/api/assess", {
          method: "POST",
          body: fd,
        });
        await loadAssessments(created.id);
        $("upload-panel").classList.add("hidden");
        showToast(`Scan complete: ${created.total_buildings} buildings classified.`);
      } catch (err) {
        showToast(`Assessment error: ${err.message}`, true);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });

    $("assessment-select").addEventListener("change", async (e) => {
      const id = e.target.value;
      if (!id) return;
      const detail = await apiFetch(`/api/assessments/${id}`);
      renderAssessment(detail);
    });

    $("btn-delete-assessment").addEventListener("click", async () => {
      if (!state.current) return;
      const id = state.current.id;
      try {
        await apiFetch(`/api/assessments/${id}`, { method: "DELETE" });
        showToast("Assessment deleted.");
        state.current = null;
        await loadAssessments();
      } catch (err) {
        showToast(`Delete failed: ${err.message}`, true);
      }
    });

    // Imagery tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const view = btn.dataset.view;
        ["annotated", "heatmap", "slider", "sidebyside"].forEach((v) => {
          $(`view-${v}`).classList.toggle("hidden", v !== view);
        });
      });
    });

    // Compare slider
    $("compare-range").addEventListener("input", (e) => {
      const pct = Number(e.target.value);
      $("compare-overlay").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      $("compare-handle").style.left = `${pct}%`;
    });

    // Map controls
    $("map-filter-damage").addEventListener("change", () => {
      if (state.current) renderMapLayers(state.current);
    });
    $("btn-fit-map").addEventListener("click", () => {
      if (state.map && state.mapBounds) {
        state.map.fitBounds(state.mapBounds, { padding: [26, 26] });
      }
    });

    // Table filters
    ["filter-search", "filter-damage", "filter-triage"].forEach((id) => {
      $(id).addEventListener("input", () => {
        if (state.current) renderBuildingsTable(state.current);
      });
      $(id).addEventListener("change", () => {
        if (state.current) renderBuildingsTable(state.current);
      });
    });

    // Reports & Export
    $("btn-dl-csv").addEventListener("click", () => {
      if (state.current) window.location.href = `/api/assessments/${state.current.id}/report/csv`;
    });
    $("btn-dl-json").addEventListener("click", () => {
      if (state.current) window.location.href = `/api/assessments/${state.current.id}/report/json`;
    });
    $("btn-dl-geojson").addEventListener("click", () => {
      if (state.current) window.location.href = `/api/assessments/${state.current.id}/report/geojson`;
    });
    $("btn-print-report").addEventListener("click", () => window.print());
  }

  async function bootstrap() {
    bindEvents();
    initMap();
    try {
      const [health, samples] = await Promise.all([
        apiFetch("/api/health"),
        apiFetch("/api/samples"),
      ]);
      updateModelBanner(health.model);
      state.samples = samples;
      renderSamples();
      await loadAssessments();
    } catch (err) {
      showToast(`Startup error: ${err.message}`, true);
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
