import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { Layers, Ruler, ShieldAlert, RotateCcw, Trash2 } from 'lucide-react';

export default function GeneratedModelViewer({
  modelGlbUrl,
  damageOverlayUrl,
  dimensions,
  inspection,
  onSelectRegion,
  selectedRegionId,
}) {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const overlayGroupRef = useRef(null);
  const modelMeshGroupRef = useRef(null);
  const measureGroupRef = useRef(null);
  const pickedPtsRef = useRef([]);

  const [showDamage, setShowDamage] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [measureMode, setMeasureMode] = useState(false);
  const [measurements, setMeasurements] = useState([]);
  const [loadingModel, setLoadingModel] = useState(true);
  const [loadError, setLoadError] = useState('');

  const measureModeRef = useRef(measureMode);
  useEffect(() => {
    measureModeRef.current = measureMode;
  }, [measureMode]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || !modelGlbUrl) return;

    setLoadingModel(true);
    setLoadError('');
    pickedPtsRef.current = [];
    setMeasurements([]);

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#06090f');
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.05, 500);
    camera.position.set(4.8, 3.8, 5.2);

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;

    // Studio Lighting + Ground Grid
    scene.add(new THREE.AmbientLight(0xffffff, 1.35));
    const keyLight = new THREE.DirectionalLight(0xfff1d6, 1.8);
    keyLight.position.set(6, 10, 7);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x7dd3fc, 0.85);
    fillLight.position.set(-6, 4, -5);
    scene.add(fillLight);

    const grid = new THREE.GridHelper(12, 24, 0xd4a359, 0x1c2536);
    grid.position.y = -0.02;
    scene.add(grid);

    const modelGroup = new THREE.Group();
    const overlayGroup = new THREE.Group();
    const measureGroup = new THREE.Group();
    scene.add(modelGroup, overlayGroup, measureGroup);
    modelMeshGroupRef.current = modelGroup;
    overlayGroupRef.current = overlayGroup;
    measureGroupRef.current = measureGroup;

    const loader = new GLTFLoader();
    let disposed = false;

    loader.load(
      modelGlbUrl,
      (gltf) => {
        if (disposed) return;
        const root = gltf.scene;
        root.traverse((child) => {
          if (child.isMesh) {
            if (!child.material) {
              child.material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.72 });
            } else {
              child.material.side = THREE.DoubleSide;
              child.material.roughness = 0.72;
            }
          }
        });
        modelGroup.add(root);

        // Fit camera cleanly around model bounds
        const box = new THREE.Box3().setFromObject(root);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z, 1.5);
        controls.target.copy(center);
        camera.position.set(center.x + maxDim * 1.15, center.y + maxDim * 0.65, center.z + maxDim * 1.35);
        controls.update();
        setLoadingModel(false);
      },
      undefined,
      () => {
        if (!disposed) {
          setLoadError('Could not load generated 3D GLB model.');
          setLoadingModel(false);
        }
      }
    );

    if (damageOverlayUrl) {
      loader.load(
        damageOverlayUrl,
        (gltf) => {
          if (disposed) return;
          const ov = gltf.scene;
          ov.traverse((child) => {
            if (child.isMesh) {
              child.material = new THREE.MeshStandardMaterial({
                color: 0xef2323,
                emissive: 0x6b0b0b,
                transparent: true,
                opacity: 0.68,
                side: THREE.DoubleSide,
                roughness: 0.45,
              });
            }
          });
          overlayGroup.add(ov);
        },
        undefined,
        () => {}
      );
    }

    // Raycast click handler for point-to-point 3D measurement
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    function onPointerDown(ev) {
      if (!measureModeRef.current || !modelMeshGroupRef.current) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(modelMeshGroupRef.current.children, true);
      if (!hits.length) return;

      const pt = hits[0].point.clone();
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.06, 14, 14),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
      );
      sphere.position.copy(pt);
      measureGroup.add(sphere);

      pickedPtsRef.current.push(pt);
      if (pickedPtsRef.current.length === 2) {
        const [a, b] = pickedPtsRef.current;
        const lineGeo = new THREE.BufferGeometry().setFromPoints([a, b]);
        const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
        measureGroup.add(line);

        const rawDist = a.distanceTo(b);
        const scaleFactor = dimensions?.width_m ? dimensions.width_m / 5.0 : 1.0;
        const metricDist = rawDist * scaleFactor;
        setMeasurements((prev) => [
          ...prev,
          {
            id: prev.length + 1,
            meters: metricDist.toFixed(2),
            dz: (Math.abs(b.y - a.y) * scaleFactor).toFixed(2),
          },
        ]);
        pickedPtsRef.current = [];
      }
    }

    renderer.domElement.addEventListener('pointerdown', onPointerDown);

    function handleResize() {
      if (!container) return;
      const w = container.clientWidth || 320;
      const h = container.clientHeight || 340;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
    window.addEventListener('resize', handleResize);
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(handleResize) : null;
    ro?.observe(container);

    let rafId = 0;
    function animate() {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }
    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      ro?.disconnect();
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      controls.dispose();
      renderer.dispose();
    };
  }, [modelGlbUrl, damageOverlayUrl, dimensions]);

  useEffect(() => {
    if (overlayGroupRef.current) {
      overlayGroupRef.current.visible = showDamage;
    }
  }, [showDamage]);

  useEffect(() => {
    if (modelMeshGroupRef.current) {
      modelMeshGroupRef.current.traverse((child) => {
        if (child.isMesh && child.material) {
          child.material.wireframe = wireframe;
        }
      });
    }
  }, [wireframe]);

  function clearMeasurements() {
    pickedPtsRef.current = [];
    setMeasurements([]);
    if (measureGroupRef.current) {
      while (measureGroupRef.current.children.length > 0) {
        measureGroupRef.current.remove(measureGroupRef.current.children[0]);
      }
    }
  }

  return (
    <div>
      {/* Toolbar */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 10,
          marginBottom: 12,
        }}
      >
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${showDamage ? 'btn-primary' : 'btn-secondary'}`}
            style={showDamage ? { background: 'linear-gradient(135deg, #ef4444, #b91c1c)', color: '#fff' } : undefined}
            onClick={() => setShowDamage((v) => !v)}
          >
            <ShieldAlert size={14} />
            <span>{showDamage ? 'Red AI Damage: ON' : 'Red AI Damage: OFF'}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm ${measureMode ? 'btn-primary' : 'btn-secondary'}`}
            style={measureMode ? { background: 'linear-gradient(135deg, #38bdf8, #0284c7)', color: '#04121f' } : undefined}
            onClick={() => setMeasureMode((v) => !v)}
          >
            <Ruler size={14} />
            <span>{measureMode ? 'Measure Mode Active (Click 2 pts)' : '3D Measure Tool'}</span>
          </button>

          <button
            type="button"
            className={`btn btn-sm ${wireframe ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setWireframe((v) => !v)}
          >
            <Layers size={14} />
            <span>{wireframe ? 'Wireframe ON' : 'Wireframe'}</span>
          </button>

          {measurements.length > 0 && (
            <button type="button" className="btn btn-secondary btn-sm" onClick={clearMeasurements}>
              <Trash2 size={14} />
              <span>Clear Ruler ({measurements.length})</span>
            </button>
          )}
        </div>

        <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          Drag: Orbit • Scroll: Zoom • Right-Drag: Pan
        </span>
      </div>

      {/* Canvas Container */}
      <div className="glass-card generated-canvas-box">
        <div ref={mountRef} style={{ width: '100%', height: '100%' }} />
        {loadingModel && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'grid',
              placeItems: 'center',
              background: 'rgba(6, 9, 15, 0.78)',
              color: 'var(--sandstone-light)',
            }}
          >
            <span className="mono">Loading Reconstructed 3D Mesh (.glb)...</span>
          </div>
        )}
        {loadError && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'grid',
              placeItems: 'center',
              background: 'rgba(6, 9, 15, 0.85)',
              color: '#fca5a5',
            }}
          >
            {loadError}
          </div>
        )}

        {/* Live Measurement Readout Overlay */}
        {measurements.length > 0 && (
          <div
            className="glass-card"
            style={{
              position: 'absolute',
              left: 14,
              bottom: 14,
              padding: '10px 14px',
              background: 'rgba(7, 10, 15, 0.9)',
              fontSize: '0.8rem',
            }}
          >
            <div className="mono" style={{ color: 'var(--cyan)', marginBottom: 4, fontWeight: 700 }}>
              3D MEASUREMENTS
            </div>
            {measurements.map((m) => (
              <div key={m.id} className="mono">
                #{m.id}: <strong>{m.meters} m</strong> (ΔH {m.dz} m)
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Detected Damage Regions */}
      {inspection?.regions?.length > 0 && (
        <div style={{ marginTop: 18 }}>
          <h4 className="display-font" style={{ margin: '0 0 10px', fontSize: '1.05rem', color: '#fca5a5' }}>
            AI Detected Surface Anomalies ({inspection.regions.length})
          </h4>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 10 }}>
            {inspection.regions.map((r) => (
              <button
                key={r.region_id}
                type="button"
                onClick={() => onSelectRegion?.(r)}
                className="glass-card"
                style={{
                  textAlign: 'left',
                  padding: '12px 14px',
                  cursor: 'pointer',
                  color: 'var(--text-primary)',
                  borderColor: selectedRegionId === r.region_id ? '#ef4444' : 'rgba(239, 68, 68, 0.25)',
                  background: selectedRegionId === r.region_id ? 'rgba(239, 68, 68, 0.14)' : 'rgba(13, 19, 30, 0.72)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <span className="mono" style={{ fontSize: '0.72rem', color: '#fca5a5' }}>
                    {r.region_id}
                  </span>
                  <span
                    className="mono"
                    style={{
                      fontSize: '0.68rem',
                      padding: '2px 7px',
                      borderRadius: 999,
                      background: 'rgba(239, 68, 68, 0.22)',
                      color: '#fecaca',
                    }}
                  >
                    {r.severity}
                  </span>
                </div>
                <div style={{ fontWeight: 700, fontSize: '0.88rem', marginBottom: 3 }}>{r.damage_type}</div>
                <div style={{ fontSize: '0.77rem', color: 'var(--text-secondary)' }}>{r.zone}</div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
