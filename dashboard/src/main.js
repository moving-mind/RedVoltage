import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import "./style.css";

const API_BASE = "http://127.0.0.1:8000/api";

// INITIALIZE GLOBE
const viewer = new Cesium.Viewer("cesiumContainer", {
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
  scene3DOnly: true,
});

// CAMERA
viewer.camera.setView({
  destination: Cesium.Cartesian3.fromDegrees(
    77.5946,
    12.9716,
    25000000
  ),
});

// BENGALURU GROUND STATION
viewer.entities.add({
  name: "Bengaluru Ground Station",

  position: Cesium.Cartesian3.fromDegrees(
    77.5946,
    12.9716,
    900
  ),

  point: {
    pixelSize: 12,
    color: Cesium.Color.RED,
    outlineColor: Cesium.Color.WHITE,
    outlineWidth: 2,
  },

  label: {
  text: "BENGALURU GROUND STATION",
  font: "bold 15px sans-serif",
  fillColor: Cesium.Color.WHITE,
  style: Cesium.LabelStyle.FILL,
  scale: 1.1,
  showBackground: true,
  backgroundColor: Cesium.Color.BLACK.withAlpha(0.45),
  backgroundPadding: new Cesium.Cartesian2(6, 4),
  pixelOffset: new Cesium.Cartesian2(0, -20),
},
});

// OBJECT COLOURS
function getObjectColor(group) {
  const value = (group || "").toUpperCase();

  if (value.includes("STARLINK")) {
    return Cesium.Color.CYAN;
  }

  if (value.includes("DEBRIS")) {
    return Cesium.Color.ORANGE;
  }

  return Cesium.Color.LIME;
}

// CREATE SIMULATED ORBIT
function createDemoOrbit(object, index) {
  const group = object.group || "OTHER";
  const color = getObjectColor(group);

  const seed = Number(object.norad_id) || index * 137 + 100;

  const baseLongitude = ((seed * 37) % 360) - 180;
  const inclination = 20 + ((seed * 13) % 55);
  const altitude = 400 + ((seed * 17) % 500);

  // Generate illustrative orbit path
  const orbitPositions = [];

  for (let i = 0; i <= 360; i += 2) {
    const angle = Cesium.Math.toRadians(i);

    const longitude =
      baseLongitude + i * 0.7;

    const normalizedLongitude =
      ((longitude + 180) % 360 + 360) % 360 - 180;

    const latitude =
      inclination * Math.sin(angle);

    orbitPositions.push(
      Cesium.Cartesian3.fromDegrees(
        normalizedLongitude,
        latitude,
        altitude
      )
    );
  }

  // Draw orbit line
  const orbit = viewer.entities.add({
    name: `${object.name} - SIMULATED ORBIT`,

    polyline: {
      positions: orbitPositions,
      width: 1.5,
      material: color.withAlpha(0.45),
    },
  });

  // Animate object along illustrative orbit
  const startTime = Cesium.JulianDate.now();

  const position = new Cesium.CallbackProperty((time) => {
    const elapsed = Cesium.JulianDate.secondsDifference(
      time,
      startTime
    );

    const angle = Cesium.Math.toRadians(
      (elapsed * 0.2 + seed * 11) % 360
    );

        const longitude =
      baseLongitude + Cesium.Math.toDegrees(angle) * 0.7;

    const normalizedLongitude =
      ((longitude + 180) % 360 + 360) % 360 - 180;

    const latitude =
      inclination * Math.sin(angle);

    return Cesium.Cartesian3.fromDegrees(
      normalizedLongitude,
      latitude,
      altitude
    );
  }, false);

  const satellite = viewer.entities.add({
    name: object.name || object.object_id,

    position,

    point: {
      pixelSize: 9,
      color,
      outlineColor: Cesium.Color.WHITE,
      outlineWidth: 1,
    },

    label: {
  text: object.name || object.object_id,
  font: "bold 13px sans-serif",
  fillColor: Cesium.Color.WHITE,
  style: Cesium.LabelStyle.FILL,
  showBackground: true,
  backgroundColor: Cesium.Color.BLACK.withAlpha(0.4),
  backgroundPadding: new Cesium.Cartesian2(5, 3),
  pixelOffset: new Cesium.Cartesian2(0, -15),
  scaleByDistance: new Cesium.NearFarScalar(
    1000000,
    1,
    20000000,
    0.5
  ),
},

    description: `
      <b>Object:</b> ${object.name || "Unknown"}<br>
      <b>NORAD ID:</b> ${object.norad_id || "N/A"}<br>
      <b>Group:</b> ${group}<br>
      <b>Position:</b> SIMULATED DEMO<br>
      <b>Altitude:</b> ${altitude} km<br>
      <br>
      These coordinates are illustrative, not actual orbital data.
    `,
  });

  return { satellite, orbit };
}

// LOAD OBJECTS FROM FASTAPI
async function loadObjects() {
  const objectList = document.getElementById("objectList");
  const objectCount = document.getElementById("objectCount");

  try {
    const response = await fetch(`${API_BASE}/objects`);

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const result = await response.json();
    const objects = Array.isArray(result) ? result : result.objects || [];

    objectCount.textContent = objects.length;
    objectList.innerHTML = "";

    if (objects.length === 0) {
      objectList.textContent = "No objects available.";
      return;
    }

    const objectEntries = [];

    objects.forEach((object, index) => {
      const visual = createDemoOrbit(object, index);

      const item = document.createElement("div");
      item.className = "object-item";

      const name = document.createElement("div");
      name.className = "object-name";
      name.textContent = object.name || object.object_id;

      const details = document.createElement("div");
      details.className = "object-details";
      details.textContent =
        `${object.group || "OTHER"} | NORAD: ${object.norad_id || "N/A"}`;

      item.appendChild(name);
      item.appendChild(details);
      item.style.cursor = "pointer";

      // Focus camera on the current animated position
      item.addEventListener("click", () => {
        const currentPosition = visual.satellite.position.getValue(
          viewer.clock.currentTime
        );

        if (currentPosition) {
          viewer.camera.flyToBoundingSphere(
            new Cesium.BoundingSphere(currentPosition, 100000),
            {
              duration: 2,
              offset: new Cesium.HeadingPitchRange(
                0,
                Cesium.Math.toRadians(-30),
                1200000
              ),
            }
          );
        }
      });

      objectList.appendChild(item);

      const group = String(object.group || "OTHER").toUpperCase();

      let category = "other";

      if (group.includes("STARLINK")) {
        category = "starlink";
      } else if (group.includes("DEBRIS")) {
        category = "debris";
      }

      objectEntries.push({
        category,
        satellite: visual.satellite,
        orbit: visual.orbit,
        item,
      });
    });

    // Filter controls
    const filterAll = document.getElementById("filterAll");
    const filterStarlink = document.getElementById("filterStarlink");
    const filterDebris = document.getElementById("filterDebris");
    const filterOther = document.getElementById("filterOther");

    function applyFilters() {
      const showStarlink = filterStarlink.checked;
      const showDebris = filterDebris.checked;
      const showOther = filterOther.checked;

      objectEntries.forEach((entry) => {
        let visible = false;

        if (entry.category === "starlink") {
          visible = showStarlink;
        } else if (entry.category === "debris") {
          visible = showDebris;
        } else {
          visible = showOther;
        }

        entry.satellite.show = visible;
        entry.orbit.show = visible;
        entry.item.style.display = visible ? "" : "none";
      });

      filterAll.checked =
        showStarlink && showDebris && showOther;
    }

    // Master checkbox
    filterAll.addEventListener("change", () => {
      filterStarlink.checked = filterAll.checked;
      filterDebris.checked = filterAll.checked;
      filterOther.checked = filterAll.checked;
      applyFilters();
    });

    // Individual category checkboxes
    [filterStarlink, filterDebris, filterOther].forEach((filter) => {
      filter.addEventListener("change", applyFilters);
    });

    applyFilters();

    viewer.clock.multiplier = 5;
    viewer.clock.shouldAnimate = true;

    console.log(`RedVoltage: ${objects.length} objects loaded onto globe.`);

  } catch (error) {
    console.error("Object loading failed:", error);
    objectCount.textContent = "--";
    objectList.textContent =
      "Backend unavailable. Start FastAPI and refresh.";
  }
}

loadObjects();

console.log("RedVoltage globe initialized.");

// MISSION CONTROL NAVIGATION
document.querySelectorAll(".nav-item[data-target]").forEach((item) => {
  item.addEventListener("click", () => {
    const target = document.getElementById(item.dataset.target);

    if (!target) return;

    document.querySelectorAll(".nav-item").forEach((nav) => {
      nav.classList.remove("active");
    });

    item.classList.add("active");

    target.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });

    if (item.dataset.target === "trackingSection") {
      setTimeout(() => viewer.resize(), 400);
    }
  });
});

// TRACKING VIEW BUTTON
const trackingButton = document.getElementById("trackingViewButton");

if (trackingButton) {
  const openTracking = () => {
    document.getElementById("trackingSection").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });

    setTimeout(() => viewer.resize(), 400);
  };

  trackingButton.addEventListener("click", openTracking);

  trackingButton.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openTracking();
    }
  });
}
