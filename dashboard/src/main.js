import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import "./style.css";

const API_BASE = "/api";
const byId = (id) => document.getElementById(id);

let viewer;
let globeInitialized = false;
let objectEntries = [];
let objectsCache = [];
let globeFeed = null;

function setText(id, value) {
  const element = byId(id);
  if (element) element.textContent = value;
}

function normalizeRows(payload) {
  if (Array.isArray(payload)) return payload;
  if (payload && typeof payload === "object") {
    for (const key of ["items", "results", "data", "alerts", "anomalies", "schedule", "objects", "records"]) {
      if (Array.isArray(payload[key])) return payload[key];
    }
  }
  return [];
}

function escapeHtml(value) {
  return String(value ?? "—")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function fetchJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

function showPage(pageId) {
  document.querySelectorAll(".page").forEach((page) => {
    page.classList.toggle("active", page.id === pageId);
  });
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.page === pageId);
  });

  if (pageId === "trackingPage") {
    requestAnimationFrame(() => {
      if (!globeInitialized) initializeGlobe();
      if (viewer) {
        setupSimulationControls();
        viewer.resize();
        viewer.scene.requestRender();
      }
    });
  }
}

document.querySelectorAll(".nav-item[data-page]").forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.page));
});
document.querySelectorAll("[data-open-page]").forEach((button) => {
  button.addEventListener("click", () => showPage(button.dataset.openPage));
});

// CESIUM GLOBE — the current mock catalogue positions are explicitly illustrative.
function getObjectColor(group) {
  const value = String(group || "").toUpperCase();
  if (value.includes("STARLINK")) return Cesium.Color.CYAN;
  if (value.includes("DEBRIS")) return Cesium.Color.ORANGE;
  return Cesium.Color.LIME;
}

function createActualOrbit(object) {
  const group = object.group || "OTHER";
  const color = getObjectColor(group);

  const feedObject = globeFeed?.objects?.find(
    (item) => String(item.id) === String(object.object_id)
  );

  if (!feedObject || !Array.isArray(feedObject.samples) || !feedObject.samples.length) {
    console.warn(`No trajectory found for object ${object.object_id}`);
    return null;
  }

  const position = new Cesium.SampledPositionProperty();
  const orbitPositions = [];

  const epoch = Cesium.JulianDate.fromIso8601(globeFeed.start_utc);

  for (const sample of feedObject.samples) {
    const [seconds, longitude, latitude, altitudeKm] = sample;

    const time = Cesium.JulianDate.addSeconds(
      epoch,
      Number(seconds),
      new Cesium.JulianDate()
    );

    const coordinates = Cesium.Cartesian3.fromDegrees(
      Number(longitude),
      Number(latitude),
      Number(altitudeKm) * 1000
    );

    position.addSample(time, coordinates);
    orbitPositions.push(coordinates);
  }

  position.setInterpolationOptions({
    interpolationDegree: 1,
    interpolationAlgorithm: Cesium.LinearApproximation
  });

  const orbit = viewer.entities.add({
    name: `${object.name || object.object_id} - SIMULATED ORBIT`,
    polyline: {
      positions: orbitPositions,
      width: 1.5,
      material: color.withAlpha(0.45)
    }
  });

  const satellite = viewer.entities.add({
    name: object.name || object.object_id,
    position,
    point: {
      pixelSize: 9,
      color,
      outlineColor: Cesium.Color.WHITE,
      outlineWidth: 1
    },
    label: {
      text: object.name || object.object_id || "Unknown object",
      font: "bold 13px sans-serif",
      fillColor: Cesium.Color.WHITE,
      style: Cesium.LabelStyle.FILL,
      showBackground: true,
      backgroundColor: Cesium.Color.BLACK.withAlpha(0.4),
      backgroundPadding: new Cesium.Cartesian2(5, 3),
      pixelOffset: new Cesium.Cartesian2(0, -15),
      scaleByDistance: new Cesium.NearFarScalar(1000000, 1, 20000000, 0.5)
    },
    description: `<b>Object:</b> ${escapeHtml(object.name || "Unknown")}<br>
      <b>NORAD ID:</b> ${escapeHtml(object.norad_id || "N/A")}<br>
      <b>Group:</b> ${escapeHtml(group)}<br>
      <b>Position:</b> SIMULATED TRAJECTORY<br>
      <b>Samples:</b> ${feedObject.samples.length}`
  });

  return { satellite, orbit };
}

function initializeGlobe() {
  if (globeInitialized || !byId("cesiumContainer")) return;
  globeInitialized = true;

  try {
    viewer = new Cesium.Viewer("cesiumContainer", {
      baseLayer: Cesium.ImageryLayer.fromProviderAsync(
        Cesium.TileMapServiceImageryProvider.fromUrl(
          Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII")
        )
      ),
      baseLayerPicker: false,
      geocoder: false,
      homeButton: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      animation: false,
      timeline: false,
      infoBox: false,
      selectionIndicator: false,
      shouldAnimate: true,
      scene3DOnly: true
    });

    viewer.camera.setView({
      destination: Cesium.Cartesian3.fromDegrees(77.5946, 12.9716, 25000000)
    });

    viewer.entities.add({
      name: "Bengaluru Ground Station",
      position: Cesium.Cartesian3.fromDegrees(77.5946, 12.9716, 900),
      point: {
        pixelSize: 12, color: Cesium.Color.RED,
        outlineColor: Cesium.Color.WHITE, outlineWidth: 2
      },
      label: {
        text: "BENGALURU GROUND STATION",
        font: "bold 15px sans-serif",
        fillColor: Cesium.Color.WHITE,
        style: Cesium.LabelStyle.FILL,
        showBackground: true,
        backgroundColor: Cesium.Color.BLACK.withAlpha(0.45),
        backgroundPadding: new Cesium.Cartesian2(6, 4),
        pixelOffset: new Cesium.Cartesian2(0, -20)
      }
    });

    setupFilters();
    renderLimitedObjects();

    if (globeFeed?.start_utc) {
      const startTime = Cesium.JulianDate.fromIso8601(globeFeed.start_utc);
      const lastSample = globeFeed.objects?.[0]?.samples?.at(-1);

      if (lastSample) {
        const endTime = Cesium.JulianDate.addSeconds(
          startTime,
          Number(lastSample[0]),
          new Cesium.JulianDate()
        );

        viewer.clock.startTime = Cesium.JulianDate.clone(startTime);
        viewer.clock.stopTime = Cesium.JulianDate.clone(endTime);
        viewer.clock.currentTime = Cesium.JulianDate.clone(startTime);
        viewer.clock.clockRange = Cesium.ClockRange.LOOP_STOP;
      }
    }

    viewer.clock.multiplier = 60;
    viewer.clock.shouldAnimate = true;
    viewer.resize();
  } catch (error) {
    console.error("Cesium initialization failed:", error);
    byId("cesiumContainer").innerHTML =
      '<div class="empty-state">The 3D globe could not initialize. Check the browser console.</div>';
  }
}
function formatSimulationTime(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  return [hours, minutes, secs]
    .map((value) => String(value).padStart(2, "0"))
    .join(":");
}

function setupSimulationControls() {
  if (!viewer || !globeFeed?.start_utc) return;

  const playButton = byId("playSimulation");
  const resetButton = byId("resetSimulation");
  const timeline = byId("simulationTimeline");
  const timeDisplay = byId("simulationTime");
  const durationDisplay = byId("simulationDuration");

  const startTime = viewer.clock.startTime;
  const stopTime = viewer.clock.stopTime;

  const duration = Cesium.JulianDate.secondsDifference(
    stopTime,
    startTime
  );

  if (duration <= 0) return;

  timeline.min = 0;
  timeline.max = duration;
  timeline.value = 0;
  timeline.disabled = false;

  durationDisplay.textContent = formatSimulationTime(duration);

  playButton.addEventListener("click", () => {
    viewer.clock.shouldAnimate = !viewer.clock.shouldAnimate;
    playButton.textContent = viewer.clock.shouldAnimate ? "PAUSE" : "PLAY";
  });

  resetButton.addEventListener("click", () => {
    viewer.clock.shouldAnimate = false;
    viewer.clock.currentTime = Cesium.JulianDate.clone(startTime);
    playButton.textContent = "PLAY";
    timeline.value = 0;
  });

  timeline.addEventListener("input", () => {
    const seconds = Number(timeline.value);

    viewer.clock.currentTime = Cesium.JulianDate.addSeconds(
      startTime,
      seconds,
      new Cesium.JulianDate()
    );

    timeDisplay.textContent = formatSimulationTime(seconds);
  });

  viewer.clock.onTick.addEventListener(() => {
    const elapsed = Cesium.JulianDate.secondsDifference(
      viewer.clock.currentTime,
      startTime
    );

    const current = Math.max(0, Math.min(duration, elapsed));

    timeline.value = current;
    timeDisplay.textContent = formatSimulationTime(current);

    if (!viewer.clock.shouldAnimate) {
      playButton.textContent = "PLAY";
    }
  });
}
function addObjectToGlobe(object, index) {
  if (!viewer || !globeFeed) return;

  const visual = createActualOrbit(object);

  if (!visual) return;

  const group = String(object.group || "OTHER").toUpperCase();

  const category = group.includes("STARLINK") ? "starlink" :
    group.includes("DEBRIS") ? "debris" : "other";

objectEntries.push({
  objectId: String(object.object_id),
  category,
  satellite: visual.satellite,
  orbit: visual.orbit,
  item: null
});
}

function focusObject(entry) {
  if (!viewer || !entry?.satellite) return;
  const position = entry.satellite.position.getValue(viewer.clock.currentTime);
  if (!position) return;
  viewer.camera.flyToBoundingSphere(new Cesium.BoundingSphere(position, 100000), {
    duration: 2,
    offset: new Cesium.HeadingPitchRange(0, Cesium.Math.toRadians(-30), 1200000)
  });
}

function applyObjectFilters() {
  const all = byId("filterAll");
  const starlink = byId("filterStarlink");
  const debris = byId("filterDebris");
  const other = byId("filterOther");
  if (!all || !starlink || !debris || !other) return;

  objectEntries.forEach((entry) => {
    const visible = entry.category === "starlink" ? starlink.checked :
      entry.category === "debris" ? debris.checked : other.checked;
    entry.satellite.show = visible;
    entry.orbit.show = visible;
    if (entry.item) entry.item.style.display = visible ? "" : "none";
  });
  all.checked = starlink.checked && debris.checked && other.checked;
}

function setupFilters() {
  const all = byId("filterAll");
  const starlink = byId("filterStarlink");
  const debris = byId("filterDebris");
  const other = byId("filterOther");
  if (!all || all.dataset.bound) return;
  all.dataset.bound = "true";
  all.addEventListener("change", () => {
    starlink.checked = all.checked;
    debris.checked = all.checked;
    other.checked = all.checked;
    applyObjectFilters();
  });
  [starlink, debris, other].forEach((input) => input.addEventListener("change", applyObjectFilters));
}

function renderLimitedObjects() {
  const selector = byId("objectLimit");
  const choice = selector?.value || "50";
  const limit = choice === "all" ? objectsCache.length : Number(choice);
  const selected = objectsCache.slice(0, limit);

  if (viewer) {
    objectEntries.forEach((entry) => {
      viewer.entities.remove(entry.satellite);
      viewer.entities.remove(entry.orbit);
    });
    objectEntries = [];
    selected.forEach((object, index) => addObjectToGlobe(object, index));
  }

  renderObjectList(selected);
  applyObjectFilters();
  setText("objectListSubtitle", `Displaying ${selected.length} of ${objectsCache.length} objects`);
}

function setupObjectLimit() {
  const selector = byId("objectLimit");
  if (!selector || selector.dataset.bound) return;
  selector.dataset.bound = "true";
  selector.value = "50";
  selector.addEventListener("change", renderLimitedObjects);
}
function renderObjectList(objects) {
  const list = byId("objectList");
  if (!list) return;
  list.replaceChildren();
  if (!objects.length) {
    list.innerHTML = '<div class="empty-state">No catalogue objects returned by the API.</div>';
    return;
  }

  objects.forEach((object, index) => {
     const entry = objectEntries.find(
       (candidate) => candidate.objectId === String(object.object_id)
     );
    const item = document.createElement("button");
    item.className = "object-item";
    item.type = "button";
    const name = document.createElement("span");
    name.className = "object-name";
    name.textContent = object.name || object.object_id || `Object ${index + 1}`;
    const details = document.createElement("span");
    details.className = "object-details";
    details.textContent = `${object.group || "OTHER"}  |  NORAD: ${object.norad_id || "N/A"}`;
    item.append(name, details);
    item.addEventListener("click", () => {
      showPage("trackingPage");
      requestAnimationFrame(() => {
        const currentEntry = objectEntries.find((candidate) => candidate.objectId === String(object.object_id));
        if (currentEntry) focusObject(currentEntry);
        else console.warn("No globe entity found for:", object.object_id);
      });
    });
    list.appendChild(item);
    if (entry) entry.item = item;
  });
  applyObjectFilters();
}

async function loadObjects() {
  try {
    const [objectsPayload, feedPayload] = await Promise.all([
      fetchJson("/objects"),
      fetchJson("/globe")
    ]);

    objectsCache = normalizeRows(objectsPayload);
    globeFeed = feedPayload;

    if (!globeFeed || !Array.isArray(globeFeed.objects) || !globeFeed.start_utc) {
      throw new Error("Invalid globe feed format.");
    }

    objectEntries = [];

    setText("objectCount", objectsCache.length);
    setText("catalogueStatus", `${objectsCache.length} objects loaded`);

    setupFilters();
    renderLimitedObjects();

    console.log(
      `Loaded ${objectsCache.length} catalogue objects and ${globeFeed.objects.length} trajectory records.`
    );

  } catch (error) {
    console.error("Object or globe feed loading failed:", error);
    setText("objectCount", "--");
    setText("catalogueStatus", "Unavailable");
    byId("objectList").innerHTML =
      '<div class="empty-state">Backend or simulation feed unavailable. Check FastAPI.</div>';
  }
}

function getValue(record, keys) {
  for (const key of keys) {
    if (record && record[key] !== undefined && record[key] !== null && record[key] !== "") return record[key];
  }
  return "—";
}

function buildTable(rows, preferredColumns, emptyMessage, actionColumn = false) {
  if (!rows.length) return `<div class="empty-state">${escapeHtml(emptyMessage)}</div>`;
  const discovered = Object.keys(rows[0] || {});
  const columns = preferredColumns.filter((key) => discovered.includes(key));
  for (const key of discovered) {
    if (columns.length >= 6) break;
    if (!columns.includes(key) && !["id", "alert_id", "explanation"].includes(key)) columns.push(key);
  }
  if (!columns.length) return '<div class="empty-state">Records returned, but no displayable fields were found.</div>';

  const head = columns.map((key) => `<th>${escapeHtml(key.replaceAll("_", " "))}</th>`).join("");
  const body = rows.map((row) => {
    const cells = columns.map((key) => `<td>${escapeHtml(typeof row[key] === "object" ? JSON.stringify(row[key]) : row[key])}</td>`).join("");
    const id = getValue(row, ["alert_id", "id", "event_id", "conjunction_id"]);
    const action = actionColumn && id !== "—"
      ? `<td><button class="small-action" data-alert-id="${escapeHtml(id)}">EXPLAIN</button></td>` : "";
    return `<tr>${cells}${action}</tr>`;
  }).join("");
  return `<table><thead><tr>${head}${actionColumn ? "<th>DETAILS</th>" : ""}</tr></thead><tbody>${body}</tbody></table>`;
}

function countByLabel(rows, terms) {
  return rows.filter((row) => {
    const text = terms.map((key) => row[key]).filter(Boolean).join(" ").toLowerCase();
    return text.includes("high") || text.includes("critical");
  }).length;
}

let alertRows = [];
async function loadAlerts() {
  const target = byId("riskTable");
  try {
    const payload = await fetchJson("/alerts");
    alertRows = normalizeRows(payload);
    const high = countByLabel(alertRows, ["risk_level", "risk", "severity", "priority", "classification"]);
    const medium = alertRows.filter((row) => /medium|moderate/i.test(
      ["risk_level", "risk", "severity", "priority", "classification"].map((key) => row[key] || "").join(" ")
    )).length;
    setText("alertCount", alertRows.length);
    setText("riskTotal", alertRows.length);
    setText("riskHigh", high);
    setText("riskMedium", medium);
    setText("riskLow", Math.max(0, alertRows.length - high - medium));
    setText("riskStatus", `${alertRows.length} records loaded`);
    target.innerHTML = buildTable(alertRows, ["alert_id", "object_id", "primary_object", "secondary_object", "risk_score", "risk_level", "tca", "miss_distance_km"], "No alert records are currently available.", true);
    byId("overviewAlerts").innerHTML = buildTable(alertRows.slice(0, 5), ["alert_id", "object_id", "risk_score", "risk_level", "miss_distance_km"], "No alert data available.");
    target.querySelectorAll("[data-alert-id]").forEach((button) => {
      button.addEventListener("click", () => explainAlert(button.dataset.alertId));
    });
  } catch (error) {
    console.warn("Alert data unavailable:", error);
    setText("alertCount", "--");
    setText("riskTotal", "--");
    setText("riskHigh", "--");
    setText("riskMedium", "--");
    setText("riskLow", "--");
    setText("riskStatus", "Pending / unavailable");
    target.innerHTML = '<div class="empty-state">Alert data is not available yet. This is expected until the risk pipeline outputs are integrated.</div>';
    byId("overviewAlerts").innerHTML = '<div class="empty-state">Risk pipeline data is pending.</div>';
  }
}

async function explainAlert(alertId) {
  const panel = byId("riskExplanation");
  panel.innerHTML = '<div class="panel-heading"><div><h3>ALERT EXPLANATION</h3><p>Loading explanation…</p></div></div>';
  try {
    const result = await fetchJson(`/alerts/${encodeURIComponent(alertId)}/explain`);
    panel.innerHTML = `<div class="panel-heading"><div><h3>ALERT EXPLANATION</h3><p>Alert ${escapeHtml(alertId)}</p></div></div><pre class="json-view">${escapeHtml(JSON.stringify(result, null, 2))}</pre>`;
  } catch (error) {
    panel.innerHTML = `<div class="panel-heading"><div><h3>ALERT EXPLANATION</h3><p>Alert ${escapeHtml(alertId)}</p></div></div><div class="empty-state">No explanation is available for this alert yet (${escapeHtml(error.message)}).</div>`;
  }
}

let anomalyRows = [];
async function loadAnomalies() {
  const target = byId("anomalyTable");
  try {
    anomalyRows = normalizeRows(await fetchJson("/anomalies"));
    const high = countByLabel(anomalyRows, ["severity", "risk_level", "priority", "status"]);
    const ids = new Set(anomalyRows.map((row) => getValue(row, ["object_id", "norad_id", "satellite_id"])).filter((id) => id !== "—"));
    setText("anomalyCount", anomalyRows.length);
    setText("anomalyTotal", anomalyRows.length);
    setText("anomalyHigh", high);
    setText("anomalyAffected", ids.size);
    setText("anomalyStatus", `${anomalyRows.length} records loaded`);
    target.innerHTML = buildTable(anomalyRows, ["anomaly_id", "object_id", "anomaly_type", "severity", "score", "timestamp", "description"], "No anomaly records are currently available.");
  } catch (error) {
    console.warn("Anomaly data unavailable:", error);
    ["anomalyCount", "anomalyTotal", "anomalyHigh", "anomalyAffected"].forEach((id) => setText(id, "--"));
    setText("anomalyStatus", "Pending / unavailable");
    target.innerHTML = '<div class="empty-state">Anomaly output is not available yet. It will populate when the intelligence pipeline is integrated.</div>';
  }
}

async function loadSchedule() {
  const target = byId("scheduleTable");
  try {
    const rows = normalizeRows(await fetchJson("/schedule"));
    const sensors = new Set(rows.map((row) => getValue(row, ["sensor_type", "sensor", "instrument"])).filter((v) => v !== "—"));
    const stations = new Set(rows.map((row) => getValue(row, ["station", "station_id", "ground_station"])).filter((v) => v !== "—"));
    setText("scheduleTotal", rows.length);
    setText("sensorTypes", sensors.size || "--");
    setText("stationCount", stations.size || "--");
    setText("scheduleStatus", `${rows.length} tasks loaded`);
    target.innerHTML = buildTable(rows, ["task_id", "sensor_type", "station", "object_id", "start_time", "end_time", "priority", "score"], "No sensor scheduling records are currently available.");
  } catch (error) {
    console.warn("Schedule data unavailable:", error);
    ["scheduleTotal", "sensorTypes", "stationCount"].forEach((id) => setText(id, "--"));
    setText("scheduleStatus", "Pending / unavailable");
    target.innerHTML = '<div class="empty-state">Sensor schedule is not available yet. It will populate when the scheduling pipeline is connected.</div>';
  }
}

async function checkBackend() {
  try {
    const health = await fetchJson("/health");
    setText("systemStatusText", "BACKEND ONLINE");
    setText("backendMetric", "ONLINE");
    setText("backendDetail", health.dataset ? `Dataset: ${health.dataset}` : "API responding");
    setText("dataModeTag", health.dataset ? String(health.dataset).toUpperCase() : "API CONNECTED");
    byId("systemStatusDot").classList.remove("offline");
  } catch (error) {
    setText("systemStatusText", "BACKEND OFFLINE");
    setText("backendMetric", "OFFLINE");
    setText("backendDetail", "FastAPI did not respond");
    setText("dataModeTag", "OFFLINE");
    byId("systemStatusDot").classList.add("offline");
  }
}

byId("refreshRisk").addEventListener("click", loadAlerts);
byId("refreshAnomalies").addEventListener("click", loadAnomalies);
byId("refreshSchedule").addEventListener("click", loadSchedule);

setupFilters();
setupObjectLimit();
await Promise.all([checkBackend(), loadObjects(), loadAlerts(), loadAnomalies(), loadSchedule()]);
console.log("RedVoltage dashboard initialized.");
setTimeout(() => {
  console.log("REDVOLTAGE GLOBE CHECK", {
    viewerExists: !!viewer,
    globeInitialized,
    totalEntities: viewer?.entities.values.length,
    satelliteEntries: objectEntries.length,
    firstSatellite: (() => {
      const e = viewer?.entities.values.find(x => x.point);
      if (!e) return "No point entity found";

      const t = viewer.clock.currentTime;

      return {
        name: e.name,
        entityVisible: e.show,
        pointShow: e.point.show,
        labelShow: e.label?.show,
        positionAvailable: !!e.position?.getValue(t),
        position: e.position?.getValue(t)
      };
      })(),
    clockAnimating: viewer?.clock.shouldAnimate,
    currentTime: viewer?.clock.currentTime
      ? Cesium.JulianDate.toIso8601(viewer.clock.currentTime)
      : null
  });
}, 5000);