import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import "./style.css";

// Create the Cesium viewer using bundled offline imagery.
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
  shouldAnimate: false,
  scene3DOnly: true,
});

// Add Bengaluru ground station marker.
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
    font: "12px sans-serif",
    fillColor: Cesium.Color.WHITE,
    outlineColor: Cesium.Color.BLACK,
    outlineWidth: 3,
    style: Cesium.LabelStyle.FILL_AND_OUTLINE,
    pixelOffset: new Cesium.Cartesian2(0, -20),
  },
});

// Set the initial camera position.
viewer.camera.setView({
  destination: Cesium.Cartesian3.fromDegrees(
    77.5946,
    12.9716,
    25000000
  ),
});viewer.resolutionScale = Math.max(window.devicePixelRatio, 3);
viewer.scene.postProcessStages.fxaa.enabled = false;

console.log("RedVoltage Cesium globe initialized.");