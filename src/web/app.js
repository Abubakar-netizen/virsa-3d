// =========================================================================
// VIRSA3D — 3D DIGITAL TWIN & AI CONSERVATION PLATFORM (THREE.JS ENGINE)
// Features:
// 1. Realistic PBR Photo-Textured 3D Model (Development Portion)
// 2. Scientific 3DGS Semantic Splats & Research Benchmarks (Research Portion)
// 3. Interactive Structural Defect Inspection (Damage Detection Module)
// =========================================================================

let scene, camera, renderer, controls;
let currentMeshGroup = new THREE.Group();
let defectPinsGroup = new THREE.Group();
let damageOverlayGroup = new THREE.Group();
let currentActiveTab = "dev";
let currentTextureMode = "texture"; // "texture", "clay", "wireframe"
let currentLod = "master"; // "master" (Original 2.92M faces) or "fast" (300k faces)
let activeModelMesh = null;
let currentPointsMesh = null;
let autoRotate = false;
let raycaster, mouse;
let defectsData = [];
let damageInspectionMeta = null;
let damageOverlayMeshes = new Map(); // defectId -> THREE.Mesh
let showDamageOverlay = true;
let showDamagePins = true;
let activeSeverityFilter = "all";
let selectedDefectId = null;
let hoveredDefectId = null;
let pointerDownPos = { x: 0, y: 0 };
let modelTransformReady = false;
let modelAlignmentPos = new THREE.Vector3();
let cameraAnimState = null;
let selectedOutlineMesh = null;

// Realistic sandstone material caches
let originalMaterials = new Map();
let clayMaterial, wireframeMaterial;

// Lighting rigs
let ambientLight, dirSunLight, fillLight, hemiLight;

// Landmark camera coordinates for the Amb Hindu Shahi Temple
const CAMERA_PRESETS = {
  "main_front": {
    pos: new THREE.Vector3(0.0, -18.5, 4.2),
    target: new THREE.Vector3(0.0, 0.0, 3.5),
    name: "🏛️ Front Portico & Sanctum Arch"
  },
  "main_oblique": {
    pos: new THREE.Vector3(14.5, -15.2, 7.8),
    target: new THREE.Vector3(0.0, 0.0, 4.0),
    name: "📐 45° Oblique Elevation"
  },
  "main_shikhara": {
    pos: new THREE.Vector3(3.2, -7.5, 12.8),
    target: new THREE.Vector3(0.0, 0.0, 7.5),
    name: "🛕 Curvilinear Shikhara Superstructure"
  },
  "main_plinth": {
    pos: new THREE.Vector3(-9.2, -8.5, -0.4),
    target: new THREE.Vector3(0.0, 0.0, 0.2),
    name: "🧱 Basal Plinth & Kanja Stone Courses"
  },
  "main_rear": {
    pos: new THREE.Vector3(0.0, 18.0, 5.0),
    target: new THREE.Vector3(0.0, 0.0, 4.0),
    name: "🏛️ Rear Elevation"
  },
  "aerial_drone": {
    pos: new THREE.Vector3(26.0, -28.0, 22.0),
    target: new THREE.Vector3(0.0, 0.0, 3.0),
    name: "🦅 Aerial Drone Overview"
  }
};

window.addEventListener("DOMContentLoaded", () => {
  initThree();
  loadDefectsData();
  loadDevelopmentModel("master");
  window.addEventListener("resize", onWindowResize);
});

function initThree() {
  const container = document.getElementById("canvas-container");
  const width = Math.max(container.clientWidth || window.innerWidth, 320);
  const height = Math.max(container.clientHeight || (window.innerHeight - 64), 240);

  // Scene setup with atmospheric fog matching the Salt Range limestone plateau
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f1d);
  scene.fog = new THREE.FogExp2(0x0a0f1d, 0.008);

  scene.add(currentMeshGroup);
  scene.add(damageOverlayGroup);
  scene.add(defectPinsGroup);
  damageOverlayGroup.visible = false;
  defectPinsGroup.visible = false;

  // Camera setup
  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
  camera.position.set(16.0, -18.0, 9.0);
  camera.up.set(0, 0, 1); // Z is vertical height

  // WebGL Renderer with High-DPI & Tone Mapping
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: false });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

  // OrbitControls
  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.screenSpacePanning = true;
  controls.maxDistance = 120;
  controls.minDistance = 0.6;
  controls.maxPolarAngle = Math.PI / 2 + 0.05; // Prevent camera from going beneath ground
  controls.target.set(0, 0, 3.5);
  controls.addEventListener("start", () => { cameraAnimState = null; });

  // Setup Natural Lighting Rig
  setupLighting();

  // Reusable Materials
  clayMaterial = new THREE.MeshStandardMaterial({
    color: 0xc8b08e,
    roughness: 0.85,
    metalness: 0.05,
    flatShading: false
  });

  wireframeMaterial = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    wireframe: true
  });

  // Raycaster for clicking red damaged areas and defect pins
  raycaster = new THREE.Raycaster();
  mouse = new THREE.Vector2();
  renderer.domElement.addEventListener("pointerdown", (e) => {
    pointerDownPos = { x: e.clientX, y: e.clientY };
  }, false);
  renderer.domElement.addEventListener("pointermove", onCanvasPointerMove, false);
  renderer.domElement.addEventListener("click", onCanvasClick, false);

  if (typeof initMeasurementModule === "function") {
    initMeasurementModule();
  }

  animate();
}

function setupLighting() {
  // Ambient Hemispheric Light (Sky + Ground reflection)
  hemiLight = new THREE.HemisphereLight(0xfff6e5, 0x334155, 0.75);
  scene.add(hemiLight);

  // Main Directional Sunlight (Simulates high Salt Range sun)
  dirSunLight = new THREE.DirectionalLight(0xfffaed, 1.4);
  dirSunLight.position.set(24, -30, 40);
  dirSunLight.castShadow = true;
  dirSunLight.shadow.mapSize.width = 2048;
  dirSunLight.shadow.mapSize.height = 2048;
  dirSunLight.shadow.bias = -0.0003;
  scene.add(dirSunLight);

  // Fill Light for deep entrance shadows
  fillLight = new THREE.DirectionalLight(0x93c5fd, 0.45);
  fillLight.position.set(-20, 25, 15);
  scene.add(fillLight);
}

function animate() {
  requestAnimationFrame(animate);

  if (autoRotate && controls) {
    controls.autoRotate = true;
    controls.autoRotateSpeed = 1.2;
  } else if (controls) {
    controls.autoRotate = false;
  }

  if (cameraAnimState) {
    const now = performance.now();
    const t = Math.min(1.0, (now - cameraAnimState.startTime) / cameraAnimState.duration);
    const ease = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(cameraAnimState.fromPos, cameraAnimState.toPos, ease);
    controls.target.lerpVectors(cameraAnimState.fromTarget, cameraAnimState.toTarget, ease);
    if (t >= 1.0) cameraAnimState = null;
  }

  // Pulsing animation for defect 3D pins and red damage overlay
  if (currentActiveTab === "damage") {
    const time = Date.now() * 0.004;
    defectPinsGroup.children.forEach((pin, i) => {
      const scale = 1.0 + 0.14 * Math.sin(time + i * 1.5);
      pin.scale.set(scale, scale, scale);
    });
    damageOverlayMeshes.forEach((mesh, defId) => {
      if (!mesh.material) return;
      if (defId === selectedDefectId) {
        mesh.material.color.setHex(0xff1e1e);
        mesh.material.opacity = 0.62 + 0.12 * Math.sin(time * 2.0);
      } else if (defId === hoveredDefectId) {
        mesh.material.color.setHex(0xff2a2a);
        mesh.material.opacity = 0.80;
      } else {
        mesh.material.color.setHex(mesh.userData.baseColor || 0xef1c1c);
        mesh.material.opacity = 0.68;
      }
    });
  }

  controls.update();
  renderer.render(scene, camera);
}

function onWindowResize() {
  const container = document.getElementById("canvas-container");
  if (!container || !camera || !renderer) return;
  const width = Math.max(container.clientWidth || window.innerWidth, 320);
  const height = Math.max(container.clientHeight || (window.innerHeight - 64), 240);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
}

// =========================================================================
// TAB SWITCHING LOGIC (SEPARATES RESEARCH FROM DEVELOPMENT)
// =========================================================================
function switchActiveTab(tabName) {
  currentActiveTab = tabName;

  // Update header tab active states
  document.getElementById("tab-dev").classList.toggle("active", tabName === "dev");
  document.getElementById("tab-research").classList.toggle("active", tabName === "research");
  document.getElementById("tab-damage").classList.toggle("active", tabName === "damage");
  const tabMeasure = document.getElementById("tab-measure");
  if (tabMeasure) tabMeasure.classList.toggle("active", tabName === "measure");

  // Update left sidebar controls visibility
  document.getElementById("controls-dev").classList.toggle("active", tabName === "dev");
  document.getElementById("controls-research").classList.toggle("active", tabName === "research");
  document.getElementById("controls-damage").classList.toggle("active", tabName === "damage");
  const ctrlMeasure = document.getElementById("controls-measure");
  if (ctrlMeasure) ctrlMeasure.classList.toggle("active", tabName === "measure");

  const measurePill = document.getElementById("measure-canvas-pill");
  if (measurePill) measurePill.classList.toggle("hidden", tabName !== "measure");
  if (typeof measurementsGroup !== "undefined") measurementsGroup.visible = (tabName === "measure");
  if (typeof measurePreviewGroup !== "undefined") measurePreviewGroup.visible = (tabName === "measure");
  if (typeof measureCursorGroup !== "undefined" && tabName !== "measure") measureCursorGroup.visible = false;

  // Update HUD indicator
  const hudTag = document.getElementById("hud-active-mode");
  if (tabName === "dev") {
    if (hudTag) hudTag.innerText = "Mode: Realistic 3D Model (Digital Twin)";
    defectPinsGroup.visible = false;
    damageOverlayGroup.visible = false;
    closeDefectPopup();
    if (!activeModelMesh) loadDevelopmentModel(currentLod);
    else currentMeshGroup.visible = true;
    if (currentPointsMesh) currentPointsMesh.visible = false;
  } else if (tabName === "research") {
    hudTag.innerText = "Mode: Research Results & Multi-Class Benchmarks";
    defectPinsGroup.visible = false;
    damageOverlayGroup.visible = false;
    closeDefectPopup();
    switchResearchArtifact("mesh");
  } else if (tabName === "damage") {
    hudTag.innerText = "Mode: AI Damage Detection (Click Red Temple Areas)";
    defectPinsGroup.visible = showDamagePins;
    damageOverlayGroup.visible = showDamageOverlay;
    if (!activeModelMesh) loadDevelopmentModel(currentLod);
    else {
      currentMeshGroup.visible = true;
      if (currentTextureMode !== "texture") setTextureMode("texture");
    }
    if (currentPointsMesh) currentPointsMesh.visible = false;
    focusDamageTemple("main");
  } else if (tabName === "measure") {
    hudTag.innerText = "Mode: Calibrated 3D Building Measurement (1:1 Meters)";
    defectPinsGroup.visible = false;
    damageOverlayGroup.visible = false;
    closeDefectPopup();
    if (!activeModelMesh) loadDevelopmentModel(currentLod);
    else {
      currentMeshGroup.visible = true;
      if (currentTextureMode !== "texture") setTextureMode("texture");
    }
    if (currentPointsMesh) currentPointsMesh.visible = false;
    if (typeof updateMeasureLiveReadout === "function") updateMeasureLiveReadout(null, null);
    if (controls && controls.target.distanceTo(new THREE.Vector3(0, 0, 3.5)) < 2.0) {
      focusDamageTemple("main");
    }
  }
}

// =========================================================================
// 1. DEVELOPMENT TWIN: LOAD AUTHENTIC TEXTURED 3D TEMPLE MODEL
// =========================================================================
function loadDevelopmentModel(lodType = "master") {
  currentLod = lodType;
  const isMaster = lodType === "master";
  showLoading(
    true,
    isMaster ? "Loading Original Master 3D Twin (2,917,998 Faces)..." : "Loading 60 FPS Web Twin (300k Faces)...",
    "Streaming 4K Sandstone Texture & Photogrammetric Geometry..."
  );

  const modelUrl = isMaster
    ? "static/amb_temple_textured_model.glb"
    : "static/amb_temple_web.glb";

  const loader = new THREE.GLTFLoader();

  loader.load(
    modelUrl,
    function (gltf) {
      // Clear previous models in group
      while (currentMeshGroup.children.length > 0) {
        const obj = currentMeshGroup.children[0];
        currentMeshGroup.remove(obj);
        if (obj.geometry) obj.geometry.dispose();
      }

      activeModelMesh = gltf.scene;

      // Align 3D coordinate axes: glTF Y-elevation -> Three.js Z-up
      activeModelMesh.rotation.x = Math.PI / 2;
      activeModelMesh.updateMatrixWorld(true);

      // Center and align geometry to coordinate origin
      const box = new THREE.Box3().setFromObject(activeModelMesh);
      const center = box.getCenter(new THREE.Vector3());
      activeModelMesh.position.sub(center);
      activeModelMesh.position.z += (box.max.z - box.min.z) * 0.48; // Elevate slightly

      // Sync exact model transform to damageOverlayGroup so red patches sit 1:1 on stone
      modelAlignmentPos.copy(activeModelMesh.position);
      modelTransformReady = true;
      syncDamageOverlayTransform();

      // Traverse meshes to configure materials & shadows
      originalMaterials.clear();
      let totalFaces = 0;

      activeModelMesh.traverse((child) => {
        if (child.isMesh) {
          child.castShadow = true;
          child.receiveShadow = true;

          if (child.geometry && child.geometry.index) {
            totalFaces += child.geometry.index.count / 3;
          } else if (child.geometry && child.geometry.attributes.position) {
            totalFaces += child.geometry.attributes.position.count / 3;
          }

          // Cache original material
          originalMaterials.set(child.id, child.material);

          // Enhance material quality for realistic sandstone look
          if (child.material) {
            child.material.roughness = isMaster ? 0.78 : 0.82;
            child.material.metalness = 0.04;
            if (child.material.map) {
              child.material.map.encoding = THREE.sRGBEncoding;
              child.material.map.anisotropy = renderer.capabilities.getMaxAnisotropy();
            }
          }
        }
      });

      currentMeshGroup.add(activeModelMesh);
      currentMeshGroup.visible = true;

      applyLodVisuals(currentLod);
      showLoading(false);
      console.log(`Loaded ${currentLod} 3D digital twin (${Math.round(totalFaces).toLocaleString()} faces) successfully.`);
    },
    function (xhr) {
      if (xhr.lengthComputable && xhr.total > 0) {
        const pct = Math.round((xhr.loaded / xhr.total) * 100);
        const mbLoaded = (xhr.loaded / (1024 * 1024)).toFixed(1);
        const mbTotal = (xhr.total / (1024 * 1024)).toFixed(1);
        const subMsg = isMaster
          ? `Streaming Original Uncompressed 2.92M Mesh: ${pct}% (${mbLoaded} / ${mbTotal} MB)`
          : `Downloading 3D geometry & texture: ${pct}% (${mbLoaded} / ${mbTotal} MB)`;
        document.getElementById("loading-sub").innerText = subMsg;
      }
    },
    function (error) {
      console.error("GLTF load failed, falling back to Web Twin:", error);
      if (lodType === "master") {
        loadDevelopmentModel("fast");
      } else {
        showLoading(false);
      }
    }
  );
}

function applyLodVisuals(lod) {
  currentLod = lod;
  const isMaster = lod === "master";

  // Update LOD buttons
  const btnFast = document.getElementById("btn-lod-fast");
  const btnMaster = document.getElementById("btn-lod-master");
  if (btnFast) btnFast.classList.toggle("active", !isMaster);
  if (btnMaster) btnMaster.classList.toggle("active", isMaster);

  // Update telemetry HUD
  const teleName = document.getElementById("tele-mesh-name");
  const teleFaces = document.getElementById("tele-faces");
  const teleAtlas = document.getElementById("tele-atlas");

  if (teleName) teleName.innerText = isMaster ? "Original Master 4K (Uncompressed)" : "Web 4K Twin (300k)";
  if (teleFaces) teleFaces.innerText = isMaster ? "2,917,998" : "300,000";
  if (teleAtlas) teleAtlas.innerText = isMaster ? "4096 x 4096 px (Authentic Sandstone)" : "4096 x 4096 px";

  // Dynamic PBR refinement based on active LOD
  if (activeModelMesh) {
    activeModelMesh.traverse((child) => {
      if (child.isMesh && child.material) {
        child.material.roughness = isMaster ? 0.78 : 0.82;
        child.material.metalness = isMaster ? 0.04 : 0.05;
        if (child.material.map) {
          child.material.map.anisotropy = isMaster ? renderer.capabilities.getMaxAnisotropy() : 4;
          child.material.map.needsUpdate = true;
        }
        child.material.needsUpdate = true;
      }
    });
  }
}

function setTextureMode(mode) {
  currentTextureMode = mode;
  document.getElementById("btn-mode-texture").classList.toggle("active", mode === "texture");
  document.getElementById("btn-mode-clay").classList.toggle("active", mode === "clay");
  document.getElementById("btn-mode-wire").classList.toggle("active", mode === "wireframe");

  if (!activeModelMesh) return;

  activeModelMesh.traverse((child) => {
    if (child.isMesh) {
      if (mode === "texture") {
        child.material = originalMaterials.get(child.id) || clayMaterial;
      } else if (mode === "clay") {
        child.material = clayMaterial;
      } else if (mode === "wireframe") {
        child.material = wireframeMaterial;
      }
    }
  });
}

function switchLod(lod) {
  if (lod === currentLod) return;
  loadDevelopmentModel(lod);
}

function changeLightingProfile(profile) {
  if (profile === "warm_sun") {
    hemiLight.color.setHex(0xfff6e5);
    dirSunLight.color.setHex(0xfffaed);
    dirSunLight.intensity = 1.4;
    scene.background.setHex(0x0a0f1d);
  } else if (profile === "golden_hour") {
    hemiLight.color.setHex(0xffddaa);
    dirSunLight.color.setHex(0xff9944);
    dirSunLight.intensity = 1.6;
    scene.background.setHex(0x1a0d0a);
  } else if (profile === "overcast") {
    hemiLight.color.setHex(0xdde4ec);
    dirSunLight.color.setHex(0xccd6e0);
    dirSunLight.intensity = 0.9;
    scene.background.setHex(0x111622);
  } else if (profile === "archaeological") {
    hemiLight.color.setHex(0xffffff);
    dirSunLight.color.setHex(0xffffff);
    dirSunLight.intensity = 1.2;
    scene.background.setHex(0x1a1a24);
  }
}

function changeSunIntensity(val) {
  dirSunLight.intensity = parseFloat(val);
  document.getElementById("val-sun-intensity").innerText = `${val}x`;
}

// =========================================================================
// 2. RESEARCH RESULTS: LOAD 3DGS SPLATS & ASPRS REFERENCE
// =========================================================================
function switchResearchArtifact(artifactType) {
  document.getElementById("btn-res-mesh").classList.toggle("active", artifactType === "mesh");
  document.getElementById("btn-res-3dgs").classList.toggle("active", artifactType === "3dgs");
  document.getElementById("btn-res-asprs").classList.toggle("active", artifactType === "asprs");

  if (artifactType === "mesh") {
    if (currentPointsMesh) currentPointsMesh.visible = false;
    currentMeshGroup.visible = true;
    setTextureMode("wireframe");
    document.getElementById("tele-mesh-name").innerText = "Research Watertight Mesh";
  } else if (artifactType === "3dgs") {
    currentMeshGroup.visible = false;
    loadPlyCloud("static/amb_temple_research_3dgs.ply", "3D Gaussian Splats");
  } else if (artifactType === "asprs") {
    currentMeshGroup.visible = false;
    loadPlyCloud("static/3dgs_structure.ply", "ASPRS Structure Cloud");
  }
}

function loadPlyCloud(plyUrl, label) {
  showLoading(true, `Streaming ${label}...`, "Loading 3D Radiance Points...");
  const loader = new THREE.PLYLoader();

  loader.load(plyUrl, function (geometry) {
    if (currentPointsMesh) {
      scene.remove(currentPointsMesh);
      currentPointsMesh.geometry.dispose();
      currentPointsMesh.material.dispose();
    }

    geometry.computeVertexNormals();
    geometry.center();

    const mat = new THREE.PointsMaterial({
      size: parseFloat(document.getElementById("slider-point-size").value),
      vertexColors: geometry.hasAttribute("color"),
      sizeAttenuation: true
    });

    if (!geometry.hasAttribute("color")) {
      mat.color.setHex(0x06b6d4);
    }

    currentPointsMesh = new THREE.Points(geometry, mat);
    currentPointsMesh.rotation.x = -Math.PI / 2; // Coordinate alignment
    scene.add(currentPointsMesh);
    currentPointsMesh.visible = true;

    document.getElementById("tele-mesh-name").innerText = label;
    document.getElementById("tele-faces").innerText = (geometry.attributes.position.count).toLocaleString() + " pts";
    showLoading(false);
  });
}

function changePointSize(val) {
  document.getElementById("val-point-size").innerText = val;
  if (currentPointsMesh && currentPointsMesh.material) {
    currentPointsMesh.material.size = parseFloat(val);
  }
}

function toggleSemanticLayer(layerName) {
  console.log(`Toggled semantic layer: ${layerName}`);
  // In per-class models, can filter specific point subsets
}

// =========================================================================
// 3. AI DAMAGE DETECTION: RED 3D OVERLAY MESHES, PINS & ANOMALY CARDS
// =========================================================================
function loadDefectsData() {
  fetch("api/damage/inspection.json?v=20261213_red2")
    .then(res => {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    })
    .catch(() => fetch("/api/damage/inspection").then(res => res.json()))
    .then(data => {
      damageInspectionMeta = data;
      defectsData = data.defects || [];
      updateHealthGauge(data);
      renderDefectList(defectsData);
      createDefect3DPins(defectsData);
      loadDamageOverlay((data.overlay_glb || "static/damage_overlay.glb") + "?v=20261213_red2");
    })
    .catch(err => {
      console.warn("Could not fetch damage inspection JSON:", err);
      defectsData = [];
      renderDefectList(defectsData);
    });
}

function updateHealthGauge(data) {
  const scoreEl = document.getElementById("health-score-num");
  const statusEl = document.getElementById("health-status-badge");
  const countEl = document.getElementById("health-anomaly-count");
  const modelEl = document.getElementById("health-ai-model");
  const circleEl = document.getElementById("health-score-circle");

  const score = data.health_score != null ? data.health_score : 75;
  if (scoreEl) scoreEl.innerText = score;
  if (statusEl) statusEl.innerText = data.structural_status || "Monitored";
  if (countEl) countEl.innerText = `${(data.defects || []).length} AI-Verified Anomalies`;
  if (modelEl) modelEl.innerText = data.ai_model || "YOLOE-11s-seg + 3D Fusion";
  if (circleEl) {
    circleEl.style.borderColor = score >= 80 ? "#10b981" : (score >= 60 ? "#f59e0b" : "#ef4444");
  }
}

function loadDamageOverlay(overlayUrl) {
  const loader = new THREE.GLTFLoader();
  loader.load(
    overlayUrl,
    function (gltf) {
      while (damageOverlayGroup.children.length > 0) {
        const obj = damageOverlayGroup.children[0];
        damageOverlayGroup.remove(obj);
      }
      damageOverlayMeshes.clear();

      const overlayScene = gltf.scene;
      overlayScene.traverse((child) => {
        if (child.isMesh) {
          // Resolve defect ID from node or mesh name (e.g. "DEF-01")
          const rawName = (child.parent && child.parent.name && child.parent.name.startsWith("DEF-"))
            ? child.parent.name
            : (child.name || "").replace(/_\d+$/, "");
          const defect = defectsData.find(d => d.id === rawName || d.mesh_node_name === rawName);
          const defId = defect ? defect.id : rawName;

          // Pure unlit formal crimson-red so warm brown sandstone shadows never turn red into brown
          const baseColor = (defect && defect.severity === "Critical") ? 0xff1111
            : (defect && defect.severity === "Moderate") ? 0xef2020 : 0xf43f3f;

          child.material = new THREE.MeshBasicMaterial({
            color: baseColor,
            transparent: true,
            opacity: 0.68,
            depthWrite: false,
            toneMapped: false,
            side: THREE.DoubleSide,
            polygonOffset: true,
            polygonOffsetFactor: -3,
            polygonOffsetUnits: -3
          });
          child.renderOrder = 5;
          child.userData = { defectId: defId, defect: defect || null, baseColor };
          if (defId) damageOverlayMeshes.set(defId, child);
        }
      });

      damageOverlayGroup.add(overlayScene);
      syncDamageOverlayTransform();
      applySeverityFilterVisibility();
      damageOverlayGroup.visible = (currentActiveTab === "damage") && showDamageOverlay;
      console.log(`Loaded red 3D damage overlay (${damageOverlayMeshes.size} clickable regions).`);
    },
    undefined,
    function (err) {
      console.warn("Could not load damage_overlay.glb:", err);
    }
  );
}

function syncDamageOverlayTransform() {
  if (!modelTransformReady) return;
  damageOverlayGroup.rotation.set(Math.PI / 2, 0, 0);
  damageOverlayGroup.position.copy(modelAlignmentPos);
  damageOverlayGroup.updateMatrixWorld(true);
}

function renderDefectList(defects) {
  const container = document.getElementById("defect-list-container");
  if (!container) return;
  container.innerHTML = "";

  const visible = activeSeverityFilter === "all"
    ? defects
    : defects.filter(d => d.severity === activeSeverityFilter);

  if (visible.length === 0) {
    container.innerHTML = `<p class="hint-text">No anomalies match the selected severity filter.</p>`;
    return;
  }

  visible.forEach((d) => {
    const item = document.createElement("div");
    item.className = `defect-card-item sev-${d.severity.toLowerCase()}` + (d.id === selectedDefectId ? " active" : "");
    item.id = `item-${d.id}`;
    item.onclick = () => focusOnDefect(d.id);

    const areaTag = d.surface_area_m2 != null ? ` • ${d.surface_area_m2} m²` : "";
    item.innerHTML = `
      <div class="def-head">
        <span class="def-id">${d.id}${areaTag}</span>
        <span class="def-badge ${d.severity.toLowerCase()}">${d.severity}</span>
      </div>
      <div class="def-title">${d.category || d.title}</div>
      <div class="def-sub">${d.location_description}</div>
    `;
    container.appendChild(item);
  });
}

function createDefect3DPins(defects) {
  while (defectPinsGroup.children.length > 0) {
    defectPinsGroup.remove(defectPinsGroup.children[0]);
  }

  defects.forEach((d) => {
    const sphereGeo = new THREE.SphereGeometry(0.28, 16, 16);
    const colorHex = d.severity === "Critical" ? 0xef4444 : (d.severity === "Moderate" ? 0xf59e0b : 0xf97316);
    const sphereMat = new THREE.MeshBasicMaterial({ color: colorHex, wireframe: true });
    const pinMesh = new THREE.Mesh(sphereGeo, sphereMat);

    const coreGeo = new THREE.SphereGeometry(0.14, 16, 16);
    const coreMat = new THREE.MeshBasicMaterial({ color: colorHex });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    pinMesh.add(coreMesh);

    pinMesh.position.set(d.coordinates.x, d.coordinates.y, d.coordinates.z);
    pinMesh.userData = d;
    defectPinsGroup.add(pinMesh);
  });

  applySeverityFilterVisibility();
  defectPinsGroup.visible = (currentActiveTab === "damage") && showDamagePins;
}

function applySeverityFilterVisibility() {
  damageOverlayMeshes.forEach((mesh, defId) => {
    const d = defectsData.find(item => item.id === defId);
    const matches = activeSeverityFilter === "all" || (d && d.severity === activeSeverityFilter);
    mesh.visible = matches;
  });
  defectPinsGroup.children.forEach((pin) => {
    const d = pin.userData;
    const matches = activeSeverityFilter === "all" || (d && d.severity === activeSeverityFilter);
    pin.visible = matches;
  });
}

function filterDefectsBySeverity(sev) {
  activeSeverityFilter = sev;
  ["all", "critical", "moderate", "minor"].forEach(s => {
    const btn = document.getElementById(`sev-filter-${s}`);
    if (btn) btn.classList.toggle("active", s.toLowerCase() === sev.toLowerCase());
  });
  renderDefectList(defectsData);
  applySeverityFilterVisibility();
}

function toggleDamageOverlay(checked) {
  showDamageOverlay = !!checked;
  damageOverlayGroup.visible = (currentActiveTab === "damage") && showDamageOverlay;
}

function toggleDamagePins(checked) {
  showDamagePins = !!checked;
  defectPinsGroup.visible = (currentActiveTab === "damage") && showDamagePins;
}

function animateCameraTo(toTarget, toPos, duration = 600) {
  if (!camera || !controls) return;
  cameraAnimState = {
    startTime: performance.now(),
    duration,
    fromPos: camera.position.clone(),
    fromTarget: controls.target.clone(),
    toPos: toPos.clone(),
    toTarget: toTarget.clone()
  };
}

function focusDamageTemple(templeKey) {
  if (!camera || !controls) return;
  if (templeKey === "west") {
    animateCameraTo(new THREE.Vector3(-44.8, 0.2, 22.0), new THREE.Vector3(-31.0, -14.0, 26.5), 650);
  } else {
    animateCameraTo(new THREE.Vector3(46.2, -2.0, 17.8), new THREE.Vector3(31.5, -16.5, 22.5), 650);
  }
}

function focusOnDefect(defectId) {
  selectDefect(defectId, true);
}

function updateSelectedDefectOutline(defectId) {
  if (selectedOutlineMesh) {
    if (selectedOutlineMesh.parent) selectedOutlineMesh.parent.remove(selectedOutlineMesh);
    if (selectedOutlineMesh.geometry) selectedOutlineMesh.geometry.dispose();
    if (selectedOutlineMesh.material) selectedOutlineMesh.material.dispose();
    selectedOutlineMesh = null;
  }
  const targetMesh = damageOverlayMeshes.get(defectId);
  if (targetMesh && targetMesh.geometry) {
    const edgeGeo = new THREE.EdgesGeometry(targetMesh.geometry, 18);
    const edgeMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.92, toneMapped: false });
    selectedOutlineMesh = new THREE.LineSegments(edgeGeo, edgeMat);
    targetMesh.add(selectedOutlineMesh);
  }
}

function selectDefect(defectId, moveCamera = true) {
  const defect = defectsData.find(d => d.id === defectId);
  if (!defect) return;

  selectedDefectId = defectId;
  updateSelectedDefectOutline(defectId);

  document.querySelectorAll(".defect-card-item").forEach(el => el.classList.remove("active"));
  const activeEl = document.getElementById(`item-${defectId}`);
  if (activeEl) {
    activeEl.classList.add("active");
    activeEl.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  showDefectPopup(defect);

  if (moveCamera) {
    moveCameraToDefect(defect);
  }

  const detailsBox = document.getElementById("active-defect-details");
  if (detailsBox) {
    const confStr = defect.confidence != null ? `${Math.round(defect.confidence * 100)}%` : "--";
    detailsBox.innerHTML = `
      <div class="cons-header"><strong>${defect.category || defect.title}</strong> (${defect.id})</div>
      <div class="cons-line"><strong>Temple Portion:</strong> ${defect.location_description}</div>
      <div class="cons-line"><strong>Severity:</strong> ${defect.severity} (${defect.severity_score != null ? defect.severity_score + "/100" : "--"}) • <strong>AI Conf:</strong> ${confStr}</div>
      <div class="cons-line"><strong>Dimensions:</strong> ${defect.dimensions}</div>
      <div class="cons-line"><strong>Root Cause:</strong> ${defect.probable_cause}</div>
      <div class="cons-action-highlight">
        <strong>Recommended Intervention:</strong><br>${defect.conservation_action}
      </div>
    `;
  }
}

function moveCameraToDefect(defect) {
  if (!defect) return;
  let toTarget, toPos;
  if (defect.camera_view && defect.camera_view.pos && defect.camera_view.target) {
    toTarget = new THREE.Vector3(...defect.camera_view.target);
    toPos = new THREE.Vector3(...defect.camera_view.pos);
  } else {
    toTarget = new THREE.Vector3(defect.coordinates.x, defect.coordinates.y, defect.coordinates.z);
    toPos = new THREE.Vector3(defect.coordinates.x - 4.5, defect.coordinates.y - 4.5, defect.coordinates.z + 2.0);
  }
  animateCameraTo(toTarget, toPos, 620);
}

function focusCameraOnActiveDefect() {
  if (!selectedDefectId) return;
  const defect = defectsData.find(d => d.id === selectedDefectId);
  if (defect) moveCameraToDefect(defect);
}

function showDefectPopup(d) {
  const card = document.getElementById("defect-popup-card");
  const sevTag = document.getElementById("pop-severity");
  sevTag.innerText = d.severity;
  sevTag.className = `popup-tag ${d.severity.toLowerCase()}`;

  const scoreEl = document.getElementById("pop-score");
  if (scoreEl) scoreEl.innerText = d.severity_score != null ? `Severity ${d.severity_score}/100` : d.id;

  document.getElementById("pop-title").innerText = `${d.id}: ${d.title}`;
  document.getElementById("pop-location").innerText = `Temple Portion: ${d.location_description}`;
  const typeEl = document.getElementById("pop-type");
  if (typeEl) typeEl.innerText = d.category || d.title;

  const confEl = document.getElementById("pop-confidence");
  if (confEl) {
    const confPct = d.confidence != null ? `${Math.round(d.confidence * 100)}%` : "N/A";
    const views = d.supporting_views != null ? ` (${d.supporting_views} multi-view confirmations)` : "";
    confEl.innerText = `${confPct}${views}`;
  }

  document.getElementById("pop-dimensions").innerText = d.dimensions;
  document.getElementById("pop-cause").innerText = d.probable_cause;
  document.getElementById("pop-action").innerText = d.conservation_action;

  const evWrap = document.getElementById("pop-evidence-wrap");
  const evImg = document.getElementById("pop-evidence-img");
  if (evWrap && evImg) {
    if (d.evidence_crop) {
      evImg.src = d.evidence_crop + "?v=20261213";
      evWrap.classList.remove("hidden");
    } else {
      evWrap.classList.add("hidden");
    }
  }
  card.classList.remove("hidden");
}

function closeDefectPopup() {
  selectedDefectId = null;
  updateSelectedDefectOutline(null);
  const card = document.getElementById("defect-popup-card");
  if (card) card.classList.add("hidden");
}

function findDefectHit(clientX, clientY) {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);

  // Prioritize clicking directly on red 3D damaged mesh patches
  if (showDamageOverlay && damageOverlayGroup.visible) {
    const overlayHits = raycaster.intersectObjects(damageOverlayGroup.children, true)
      .filter(h => h.object.visible && h.object.userData && h.object.userData.defectId);
    if (overlayHits.length > 0) {
      return overlayHits[0].object.userData.defectId;
    }
  }

  // Fallback to 3D beacon pins
  if (showDamagePins && defectPinsGroup.visible) {
    const pinHits = raycaster.intersectObjects(defectPinsGroup.children, true);
    if (pinHits.length > 0) {
      let clickedPin = pinHits[0].object;
      while (clickedPin.parent && clickedPin.parent !== defectPinsGroup) {
        clickedPin = clickedPin.parent;
      }
      if (clickedPin.visible && clickedPin.userData && clickedPin.userData.id) {
        return clickedPin.userData.id;
      }
    }
  }
  return null;
}

function onCanvasPointerMove(event) {
  if (currentActiveTab === "measure" && typeof handleMeasurePointerMove === "function") {
    handleMeasurePointerMove(event);
    return;
  }
  if (currentActiveTab !== "damage") {
    if (hoveredDefectId !== null) {
      hoveredDefectId = null;
      renderer.domElement.style.cursor = "grab";
    }
    return;
  }
  const hitId = findDefectHit(event.clientX, event.clientY);
  hoveredDefectId = hitId;
  renderer.domElement.style.cursor = hitId ? "pointer" : "grab";
}

function onCanvasClick(event) {
  if (currentActiveTab === "measure" && typeof handleMeasureClick === "function") {
    handleMeasureClick(event);
    return;
  }
  if (currentActiveTab !== "damage") return;
  const dx = event.clientX - pointerDownPos.x;
  const dy = event.clientY - pointerDownPos.y;
  if (Math.hypot(dx, dy) > 6) return; // Ignore orbit/pan drag releases

  const hitId = findDefectHit(event.clientX, event.clientY);
  if (hitId) {
    const defect = defectsData.find(d => d.id === hitId);
    let shouldFly = true;
    if (defect && defect.coordinates) {
      const targetV = new THREE.Vector3(defect.coordinates.x, defect.coordinates.y, defect.coordinates.z);
      shouldFly = camera.position.distanceTo(targetV) > 8.5;
    }
    selectDefect(hitId, shouldFly);
  }
}

// =========================================================================
// CAMERA PRESETS & HUD CONTROLS
// =========================================================================
function setCameraPreset(presetKey) {
  const p = CAMERA_PRESETS[presetKey];
  if (!p) return;

  camera.position.copy(p.pos);
  controls.target.copy(p.target);
  controls.update();

  const hudTag = document.getElementById("hud-active-mode");
  hudTag.innerText = `View: ${p.name}`;
}

function resetCamera() {
  camera.position.set(16.0, -18.0, 9.0);
  controls.target.set(0, 0, 3.5);
  controls.update();
}

function toggleAutoRotate() {
  autoRotate = !autoRotate;
  const btn = document.getElementById("btn-autorotate-dev");
  if (btn) btn.innerText = `Auto-Rotate: ${autoRotate ? "ON" : "OFF"}`;
  if (btn) btn.classList.toggle("active", autoRotate);
}

function captureSnapshot() {
  renderer.render(scene, camera);
  const dataURL = renderer.domElement.toDataURL("image/png");
  const a = document.createElement("a");
  a.href = dataURL;
  a.download = `virsa3d_amb_temple_${Date.now()}.png`;
  a.click();
}

function updatePanelStates() {
  const metaPanel = document.getElementById("meta-panel");
  const metricsPanel = document.getElementById("metrics-panel");
  const backdrop = document.getElementById("slide-backdrop");
  const btnMeta = document.getElementById("btn-meta-panel");
  const btnMetrics = document.getElementById("btn-metrics-panel");

  const isMetaActive = metaPanel && metaPanel.classList.contains("active");
  const isMetricsActive = metricsPanel && metricsPanel.classList.contains("active");
  const anyActive = isMetaActive || isMetricsActive;

  if (backdrop) {
    backdrop.classList.toggle("active", anyActive);
  }

  if (metaPanel) {
    metaPanel.setAttribute("aria-hidden", !isMetaActive);
  }
  if (metricsPanel) {
    metricsPanel.setAttribute("aria-hidden", !isMetricsActive);
  }

  if (btnMeta) {
    btnMeta.classList.toggle("active", isMetaActive);
  }
  if (btnMetrics) {
    btnMetrics.classList.toggle("active", isMetricsActive);
  }
}

function togglePanel(panelId) {
  const panel = document.getElementById(panelId);
  if (!panel) return;

  const isCurrentlyActive = panel.classList.contains("active");

  // Close all slide panels first
  ["meta-panel", "metrics-panel"].forEach(id => {
    const other = document.getElementById(id);
    if (other) other.classList.remove("active");
  });

  // If it was closed, open it now
  if (!isCurrentlyActive) {
    panel.classList.add("active");
  }

  updatePanelStates();
}

function closePanel(panelId) {
  const panel = document.getElementById(panelId);
  if (panel) {
    panel.classList.remove("active");
  }
  updatePanelStates();
}

function closeAllPanels() {
  ["meta-panel", "metrics-panel"].forEach(id => {
    const p = document.getElementById(id);
    if (p) p.classList.remove("active");
  });
  updatePanelStates();
}

// Global ESC/Enter/Backspace shortcuts for panels, popups, and 3D measurement
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeAllPanels();
    closeDefectPopup();
    if (currentActiveTab === "measure" && typeof activeMeasurePoints !== "undefined" && activeMeasurePoints.length > 0) {
      activeMeasurePoints = [];
      if (typeof rebuildActivePreviewVisuals === "function") rebuildActivePreviewVisuals(null);
    }
  } else if (e.key === "Enter" && currentActiveTab === "measure") {
    if (typeof finishActiveMeasurement === "function") finishActiveMeasurement();
  } else if (e.key === "Backspace" && currentActiveTab === "measure") {
    if (typeof undoLastMeasurePoint === "function") undoLastMeasurePoint();
  }
});

function showLoading(show, title = "", sub = "") {
  const overlay = document.getElementById("loading-overlay");
  if (!overlay) return;
  overlay.style.display = show ? "flex" : "none";
  if (title) document.getElementById("loading-text").innerText = title;
  if (sub) document.getElementById("loading-sub").innerText = sub;
}
