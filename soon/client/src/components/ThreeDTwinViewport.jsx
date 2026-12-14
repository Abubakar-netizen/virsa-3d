import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  Camera,
  Download,
  ExternalLink,
  Layers,
  Maximize2,
  Minimize2,
  RotateCw,
  Zap,
  FlaskConical,
} from 'lucide-react';

const CAMERA_PRESETS = {
  oblique: { pos: [14.5, -15.2, 7.8], target: [0, 0, 4.0], label: '45° Oblique' },
  front: { pos: [0, -18.5, 4.2], target: [0, 0, 3.5], label: 'Front Portico' },
  shikhara: { pos: [3.2, -7.5, 12.8], target: [0, 0, 7.5], label: 'Shikhara Apex' },
  aerial: { pos: [26.0, -28.0, 22.0], target: [0, 0, 3.0], label: 'Aerial Drone' },
};

export default function ThreeDTwinViewport({ site }) {
  const hasFastGlb = Boolean(site?.modelFastGlbUrl);
  const hasEmbed = Boolean(site?.modelEmbedUrl);

  const [viewMode, setViewMode] = useState(hasFastGlb ? 'fast' : 'research');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [surfaceMode, setSurfaceMode] = useState('texture');
  const [autoRotate, setAutoRotate] = useState(true);
  const [loadProgress, setLoadProgress] = useState(0);
  const [loadingModel, setLoadingModel] = useState(hasFastGlb);
  const [loadError, setLoadError] = useState('');

  const mountRef = useRef(null);
  const engineRef = useRef(null);
  const autoRotateRef = useRef(autoRotate);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
    if (engineRef.current?.controls) {
      engineRef.current.controls.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  // Reset default mode when site changes
  useEffect(() => {
    setViewMode(site?.modelFastGlbUrl ? 'fast' : 'research');
  }, [site?.slug, site?.modelFastGlbUrl]);

  // Native Three.js Fast WebGL Twin
  useEffect(() => {
    if (viewMode !== 'fast' || !site?.modelFastGlbUrl || !mountRef.current) return;

    const container = mountRef.current;
    const width = Math.max(container.clientWidth || 800, 320);
    const height = Math.max(container.clientHeight || 580, 320);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070a10);
    scene.fog = new THREE.FogExp2(0x070a10, 0.0075);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
    camera.up.set(0, 0, 1);
    camera.position.set(16.0, -18.0, 9.0);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.screenSpacePanning = true;
    controls.maxDistance = 110;
    controls.minDistance = 1.8;
    controls.maxPolarAngle = Math.PI / 2 + 0.06;
    controls.target.set(0, 0, 3.5);
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 0.95;

    // Salt Range Natural Lighting Rig
    const hemiLight = new THREE.HemisphereLight(0xfff6e5, 0x263244, 0.9);
    scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(0xfffaed, 1.5);
    sunLight.position.set(24, -30, 40);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.width = 2048;
    sunLight.shadow.mapSize.height = 2048;
    sunLight.shadow.bias = -0.0003;
    scene.add(sunLight);

    const fillLight = new THREE.DirectionalLight(0x7dd3fc, 0.45);
    fillLight.position.set(-20, 25, 15);
    scene.add(fillLight);

    const clayMaterial = new THREE.MeshStandardMaterial({
      color: 0xd1b38a,
      roughness: 0.86,
      metalness: 0.05,
    });

    const wireMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
    });

    const originalMaterials = new Map();
    let loadedRoot = null;
    let disposed = false;
    let rafId = 0;

    engineRef.current = {
      scene,
      camera,
      renderer,
      controls,
      applySurface(mode) {
        if (!loadedRoot) return;
        loadedRoot.traverse((child) => {
          if (!child.isMesh) return;
          if (mode === 'texture') {
            const orig = originalMaterials.get(child.uuid);
            if (orig) child.material = orig;
          } else if (mode === 'clay') {
            child.material = clayMaterial;
          } else if (mode === 'wireframe') {
            child.material = wireMaterial;
          }
        });
      },
      setPreset(key) {
        const p = CAMERA_PRESETS[key];
        if (!p) return;
        camera.position.set(...p.pos);
        controls.target.set(...p.target);
        controls.update();
      },
      snapshot() {
        renderer.render(scene, camera);
        const url = renderer.domElement.toDataURL('image/png');
        const link = document.createElement('a');
        link.href = url;
        link.download = `${site.slug}-virsa3d.png`;
        link.click();
      },
    };

    setLoadingModel(true);
    setLoadProgress(0);
    setLoadError('');

    const loader = new GLTFLoader();
    loader.load(
      site.modelFastGlbUrl,
      (gltf) => {
        if (disposed) return;
        loadedRoot = gltf.scene;
        loadedRoot.rotation.x = Math.PI / 2;
        loadedRoot.updateMatrixWorld(true);

        const box = new THREE.Box3().setFromObject(loadedRoot);
        const center = box.getCenter(new THREE.Vector3());
        loadedRoot.position.sub(center);
        loadedRoot.position.z += (box.max.z - box.min.z) * 0.48;

        loadedRoot.traverse((child) => {
          if (child.isMesh) {
            originalMaterials.set(child.uuid, child.material);
            child.castShadow = true;
            child.receiveShadow = true;
          }
        });

        scene.add(loadedRoot);
        setLoadingModel(false);
        setLoadProgress(100);
      },
      (xhr) => {
        if (disposed) return;
        if (xhr.total && xhr.total > 0) {
          setLoadProgress(Math.min(99, Math.round((xhr.loaded / xhr.total) * 100)));
        }
      },
      () => {
        if (disposed) return;
        setLoadingModel(false);
        setLoadError('Fast WebGL stream failed to load. Try switching to Research Studio mode.');
      }
    );

    const handleResize = () => {
      if (!mountRef.current) return;
      const w = Math.max(mountRef.current.clientWidth || 800, 320);
      const h = Math.max(mountRef.current.clientHeight || 580, 320);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    const animate = () => {
      if (disposed) return;
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.dispose();
      clayMaterial.dispose();
      wireMaterial.dispose();
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
      engineRef.current = null;
    };
  }, [viewMode, site?.modelFastGlbUrl, site?.slug]);

  useEffect(() => {
    engineRef.current?.applySurface(surfaceMode);
  }, [surfaceMode]);

  if (!hasFastGlb && !hasEmbed) {
    return (
      <div className="glass-card" style={{ padding: 36, textAlign: 'center' }}>
        <span className="status-badge status-in_progress" style={{ marginBottom: 14 }}>
          {site?.status?.replace('_', ' ') || 'Upcoming'}
        </span>
        <h3 className="display-font" style={{ margin: '8px 0 12px', fontSize: '1.5rem' }}>
          3D Digital Twin In Preparation
        </h3>
        <p style={{ color: 'var(--text-secondary)', maxWidth: 580, margin: '0 auto' }}>
          This Soon Valley monument is scheduled for 3-Tier Cross-View UAV acquisition and Meta SAM 2.1 semantic reconstruction. Vote to prioritize this site next!
        </p>
      </div>
    );
  }

  return (
    <div className="twin-frame-wrapper">
      {/* Top Toolbar */}
      <div className="twin-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className="status-badge status-live">
            {viewMode === 'fast' ? '⚡ Fast 60 FPS Web Twin (7.45 MB)' : '🔬 Full Research Studio (92.9 MB Master)'}
          </span>
          <strong style={{ fontSize: '0.94rem' }}>{site.name}</strong>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {hasFastGlb && (
            <button
              type="button"
              className={`btn btn-sm ${viewMode === 'fast' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setViewMode('fast')}
              title="Loads 300k-face 7.45 MB Web Twin ~12x faster for tourists and students"
            >
              <Zap size={14} />
              <span>Fast Web Twin</span>
            </button>
          )}

          {hasEmbed && (
            <button
              type="button"
              className={`btn btn-sm ${viewMode === 'research' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setViewMode('research')}
              title="Loads the full 92.9 MB 2.92M-face Master & 3DGS Research Benchmarks"
            >
              <FlaskConical size={14} />
              <span>2.92M Master + 3DGS</span>
            </button>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setIsFullscreen((prev) => !prev)}
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            <span>{isFullscreen ? 'Compact' : 'Expand'}</span>
          </button>

          {site.modelEmbedUrl && (
            <a href={site.modelEmbedUrl} target="_blank" rel="noopener noreferrer" className="btn btn-cyan btn-sm">
              <ExternalLink size={14} />
              <span>GitHub App</span>
            </a>
          )}

          {site.modelDownloadUrl && (
            <a href={site.modelDownloadUrl} target="_blank" rel="noopener noreferrer" className="btn btn-secondary btn-sm">
              <Download size={14} />
              <span>Master GLB</span>
            </a>
          )}
        </div>
      </div>

      {/* Fast Native Three.js Viewport */}
      {viewMode === 'fast' && hasFastGlb && (
        <div style={{ position: 'relative' }}>
          <div
            ref={mountRef}
            style={{
              width: '100%',
              height: isFullscreen ? '82vh' : '600px',
              background: '#070a10',
              cursor: 'grab',
            }}
          />

          {/* Loading Progress Overlay */}
          {loadingModel && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                padding: 24,
                background: 'rgba(7, 10, 16, 0.84)',
                backdropFilter: 'blur(8px)',
                textAlign: 'center',
              }}
            >
              <span className="eyebrow" style={{ marginBottom: 14 }}>
                <Zap size={13} />
                Streaming Lightweight 300k Web Twin (7.45 MB)
              </span>
              <div
                style={{
                  width: 'min(360px, 85%)',
                  height: 10,
                  borderRadius: 999,
                  background: 'rgba(255,255,255,0.1)',
                  overflow: 'hidden',
                  marginBottom: 10,
                }}
              >
                <div
                  style={{
                    width: `${Math.max(loadProgress, 8)}%`,
                    height: '100%',
                    background: 'linear-gradient(90deg, #d4a359, #2dd4bf)',
                    transition: 'width 0.2s ease',
                  }}
                />
              </div>
              <p className="mono" style={{ margin: 0, fontSize: '0.84rem', color: 'var(--sandstone-light)' }}>
                {loadProgress > 0 ? `${loadProgress}% loaded` : 'Connecting to GitHub Pages CDN...'}
              </p>
              <p style={{ margin: '6px 0 0', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                12× faster than the 92.9 MB uncompressed Master · Cached automatically for instant repeat visits
              </p>
            </div>
          )}

          {loadError && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                background: 'rgba(7, 10, 16, 0.92)',
                padding: 24,
                textAlign: 'center',
              }}
            >
              <div>
                <p style={{ color: '#fca5a5', marginBottom: 14 }}>{loadError}</p>
                {hasEmbed && (
                  <button type="button" className="btn btn-primary btn-sm" onClick={() => setViewMode('research')}>
                    Open GitHub Pages Viewer
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Bottom Interactive Controls Strip */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 10,
              padding: '12px 18px',
              background: 'rgba(9, 13, 20, 0.96)',
              borderTop: '1px solid var(--border-subtle)',
            }}
          >
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginRight: 4 }}>
                <Layers size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                Surface:
              </span>
              {[
                { key: 'texture', label: 'Stone Texture' },
                { key: 'clay', label: 'Clay' },
                { key: 'wireframe', label: 'Wireframe' },
              ].map((m) => (
                <button
                  key={m.key}
                  type="button"
                  className={`btn btn-sm ${surfaceMode === m.key ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setSurfaceMode(m.key)}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
                <button
                  key={key}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => engineRef.current?.setPreset(key)}
                >
                  {preset.label}
                </button>
              ))}
              <button
                type="button"
                className={`btn btn-sm ${autoRotate ? 'btn-cyan' : 'btn-secondary'}`}
                onClick={() => setAutoRotate((v) => !v)}
              >
                <RotateCw size={13} />
                <span>{autoRotate ? 'Spin: ON' : 'Spin: OFF'}</span>
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => engineRef.current?.snapshot()}
                title="Save PNG snapshot"
              >
                <Camera size={13} />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Full GitHub Pages Research Mode */}
      {viewMode === 'research' && hasEmbed && (
        <div>
          <iframe
            title={`${site.name} Full Research Digital Twin`}
            src={site.modelEmbedUrl}
            className={`twin-iframe ${isFullscreen ? 'fullscreen' : ''}`}
            loading="lazy"
            allow="fullscreen; xr-spatial-tracking"
            sandbox="allow-scripts allow-same-origin allow-popups allow-downloads"
          />
          <div
            style={{
              padding: '10px 20px',
              background: 'rgba(9, 13, 20, 0.96)',
              borderTop: '1px solid var(--border-subtle)',
              fontSize: '0.8rem',
              color: 'var(--text-secondary)',
            }}
          >
            Research Studio streams the full 92.9 MB Master GLB (2.92M faces) plus 3DGS Field and ASPRS LAS semantic layers. For instant loading, switch back to <strong>Fast Web Twin</strong> above.
          </div>
        </div>
      )}
    </div>
  );
}
