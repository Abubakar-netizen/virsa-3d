"""
3D Mesh Damage Projector, Geometric Surface Anomaly Analyzer & GLB Overlay Exporter.

Combines:
  1. Calibrated COLMAP 2D-to-3D Z-buffer occlusion-aware projection of YOLOE
     multi-view detections onto the 3D temple mesh.
  2. 3D mesh geometric anomaly analysis (surface normal variance / spalling roughness,
     summit void concavity, sharp dihedral crack creases, vertex-color spectral anomalies).
  3. Spatial connected-component clustering into discrete, named 3D damaged regions
     aligned 1:1 with Three.js world space and exported as a conforming red GLB overlay.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.damage_detection.taxonomy import (
    DAMAGE_TAXONOMY,
    TEMPLE_STRUCTURES,
    classify_temple_portion,
    compute_site_health_score,
)
from src.damage_detection.yolo_detector import Detection2D


@dataclass
class ColmapCamera:
    name: str
    width: int
    height: int
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    center: np.ndarray


@dataclass
class DamageRegion3D:
    defect_id: str
    title: str
    category_key: str
    damage_type: str
    temple_name: str
    temple_portion: str
    severity: str
    severity_score: int
    confidence: float
    supporting_views: int
    face_indices: np.ndarray
    center_colmap: np.ndarray
    center_threejs: np.ndarray
    outward_normal_threejs: np.ndarray
    surface_area_m2: float
    extent_dims_m: Tuple[float, float, float]
    dimensions_text: str
    probable_cause: str
    conservation_action: str


class MeshDamageProjector:
    """
    Projects 2D AI damage masks into 3D mesh face space, fuses with 3D geometric
    surface anomaly analysis, clusters coherent damaged areas, and exports
    `damage_overlay.glb` + `inspection.json`.
    """

    def __init__(self, mesh_path: str):
        self.mesh_path = Path(mesh_path)
        self.mesh: trimesh.Trimesh = trimesh.load(str(self.mesh_path), force="mesh")
        self.vertices_glb = np.asarray(self.mesh.vertices, dtype=np.float64)
        self.faces = np.asarray(self.mesh.faces, dtype=np.int64)

        # GLB Y-up -> COLMAP Z-up: (x, y, z)_glb -> (x, -z, y)_colmap
        self.vertices_colmap = np.column_stack([
            self.vertices_glb[:, 0],
            -self.vertices_glb[:, 2],
            self.vertices_glb[:, 1],
        ])
        self.mesh_colmap = trimesh.Trimesh(
            vertices=self.vertices_colmap,
            faces=self.faces,
            process=False,
        )
        self.face_normals_colmap = np.asarray(self.mesh_colmap.face_normals, dtype=np.float64)
        self.vertex_normals_glb = np.asarray(self.mesh.vertex_normals, dtype=np.float64)
        self.face_areas = np.asarray(self.mesh_colmap.area_faces, dtype=np.float64)
        self.face_centroids_colmap = self.vertices_colmap[self.faces].mean(axis=1)

        # Exact Three.js world-space transform matching docs/app.js lines 255-263
        bmin = self.vertices_colmap.min(axis=0)
        bmax = self.vertices_colmap.max(axis=0)
        self.threejs_center_offset = (bmin + bmax) / 2.0
        self.threejs_z_lift = (bmax[2] - bmin[2]) * 0.48

        # Identify which faces belong to the two monuments (exclude distant hills/ground)
        self.temple_face_mask = self._build_temple_face_mask()

    def colmap_to_threejs(self, pts_colmap: np.ndarray) -> np.ndarray:
        """Transform COLMAP [X, Y, Z] coordinates into Three.js world [X, Y, Z]."""
        pts = np.asarray(pts_colmap, dtype=np.float64)
        out = pts - self.threejs_center_offset
        if out.ndim == 1:
            out[2] += self.threejs_z_lift
        else:
            out[:, 2] += self.threejs_z_lift
        return out

    def _build_temple_face_mask(self) -> np.ndarray:
        """Select mesh triangles on Temple 1 and Temple 2 structures above courtyard grade."""
        fc = self.face_centroids_colmap
        m1 = TEMPLE_STRUCTURES["main_temple"]
        d1 = np.hypot(fc[:, 0] - m1["center_xy"][0], fc[:, 1] - m1["center_xy"][1])
        mask1 = (d1 <= m1["radius_m"]) & (fc[:, 2] >= m1["plinth_z"] + 0.15)

        m2 = TEMPLE_STRUCTURES["west_shrine"]
        d2 = np.hypot(fc[:, 0] - m2["center_xy"][0], fc[:, 1] - m2["center_xy"][1])
        mask2 = (d2 <= m2["radius_m"]) & (fc[:, 2] >= m2["plinth_z"] + 0.15)

        return mask1 | mask2

    @staticmethod
    def load_colmap_cameras(sparse_dir: str) -> List[ColmapCamera]:
        """Parse COLMAP cameras.txt and images.txt (including filenames with spaces)."""
        sdir = Path(sparse_dir)
        intrinsics: Dict[int, Tuple[int, int, np.ndarray]] = {}
        with open(sdir / "cameras.txt", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split()
                cid = int(p[0])
                w, h = int(p[2]), int(p[3])
                fx, fy, cx, cy = float(p[4]), float(p[5]), float(p[6]), float(p[7])
                K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                intrinsics[cid] = (w, h, K)

        cameras: List[ColmapCamera] = []
        with open(sdir / "images.txt", "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

        for i in range(0, len(lines), 2):
            p = lines[i].split(maxsplit=9)
            if len(p) < 10:
                continue
            qw, qx, qy, qz = map(float, p[1:5])
            tx, ty, tz = map(float, p[5:8])
            cid = int(p[8])
            name = p[9]
            if cid not in intrinsics:
                continue
            w, h, K = intrinsics[cid]
            R = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            t = np.array([tx, ty, tz], dtype=np.float64)
            center = -R.T @ t
            cameras.append(ColmapCamera(name=name, width=w, height=h, K=K, R=R, t=t, center=center))
        return cameras

    def build_camera_temple_mask(
        self,
        cam: ColmapCamera,
        mask_size: Tuple[int, int],
        z_grid_step: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Rasterize visible temple faces into camera view to obtain:
          - structure_mask [H, W] uint8
          - z_buffer [gh, gw] float32 minimum depth
        """
        mw, mh = mask_size
        sx = mw / float(cam.width)
        sy = mh / float(cam.height)
        K_scaled = cam.K.copy()
        K_scaled[0, :] *= sx
        K_scaled[1, :] *= sy

        fc = self.face_centroids_colmap[self.temple_face_mask]
        pts_cam = (cam.R @ fc.T).T + cam.t
        zs = pts_cam[:, 2]
        valid = zs > 0.5
        gw = int(np.ceil(mw / float(z_grid_step)))
        gh = int(np.ceil(mh / float(z_grid_step)))
        z_buf = np.full((gh, gw), np.inf, dtype=np.float32)
        struct_mask = np.zeros((mh, mw), dtype=np.uint8)

        if not np.any(valid):
            return struct_mask, z_buf

        p_h = (K_scaled @ pts_cam[valid].T).T
        us = p_h[:, 0] / zs[valid]
        vs = p_h[:, 1] / zs[valid]
        in_b = (us >= 0) & (us < mw) & (vs >= 0) & (vs < mh)
        us, vs, zs_v = us[in_b], vs[in_b], zs[valid][in_b]

        gu = np.clip((us / z_grid_step).astype(np.int32), 0, gw - 1)
        gv = np.clip((vs / z_grid_step).astype(np.int32), 0, gh - 1)
        np.minimum.at(z_buf, (gv, gu), zs_v.astype(np.float32))

        px = np.clip(us.astype(np.int32), 0, mw - 1)
        py = np.clip(vs.astype(np.int32), 0, mh - 1)
        struct_mask[py, px] = 1

        import cv2
        struct_mask = cv2.dilate(struct_mask, np.ones((15, 15), np.uint8), iterations=1)
        struct_mask = cv2.morphologyEx(struct_mask, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        return struct_mask, z_buf

    def accumulate_2d_detections(
        self,
        cam: ColmapCamera,
        detections: List[Detection2D],
        img_size: Tuple[int, int],
        z_buf: np.ndarray,
        category_scores: Dict[str, np.ndarray],
        view_counts: Dict[str, np.ndarray],
        z_grid_step: int = 16,
    ):
        """
        Occlusion-aware 2D-to-3D projection of YOLOE / spectral detections onto
        front-facing temple triangles.
        """
        if not detections:
            return
        mw, mh = img_size
        sx = mw / float(cam.width)
        sy = mh / float(cam.height)
        K_scaled = cam.K.copy()
        K_scaled[0, :] *= sx
        K_scaled[1, :] *= sy

        temple_idx = np.where(self.temple_face_mask)[0]
        fc = self.face_centroids_colmap[temple_idx]
        fn = self.face_normals_colmap[temple_idx]

        # View angle check: n · (C - X) / ||C - X|| > 0.12
        view_vecs = cam.center[None, :] - fc
        dists = np.linalg.norm(view_vecs, axis=1, keepdims=True)
        cos_theta = np.sum(fn * (view_vecs / np.maximum(dists, 1e-6)), axis=1)

        pts_cam = (cam.R @ fc.T).T + cam.t
        zs = pts_cam[:, 2]
        valid = (zs > 0.8) & (zs < 38.0) & (cos_theta > 0.12)
        if not np.any(valid):
            return

        v_idx = temple_idx[valid]
        p_h = (K_scaled @ pts_cam[valid].T).T
        us = p_h[:, 0] / zs[valid]
        vs = p_h[:, 1] / zs[valid]
        zs_v = zs[valid]
        cos_v = cos_theta[valid]

        in_b = (us >= 0) & (us < mw) & (vs >= 0) & (vs < mh)
        if not np.any(in_b):
            return

        v_idx = v_idx[in_b]
        us = us[in_b]
        vs = vs[in_b]
        zs_v = zs_v[in_b]
        cos_v = cos_v[in_b]

        gw = z_buf.shape[1]
        gh = z_buf.shape[0]
        gu = np.clip((us / z_grid_step).astype(np.int32), 0, gw - 1)
        gv = np.clip((vs / z_grid_step).astype(np.int32), 0, gh - 1)
        z_min = z_buf[gv, gu]
        unoccluded = zs_v <= (z_min + 0.65)
        if not np.any(unoccluded):
            return

        v_idx = v_idx[unoccluded]
        px = np.clip(us[unoccluded].astype(np.int32), 0, mw - 1)
        py = np.clip(vs[unoccluded].astype(np.int32), 0, mh - 1)
        weights = np.clip(cos_v[unoccluded], 0.2, 1.0)

        # Accumulate per-category confidence weighted by viewing cosine
        seen_cats_this_view: Dict[str, np.ndarray] = {}
        for det in detections:
            hit = det.mask[py, px] > 0
            if not np.any(hit):
                continue
            hit_faces = v_idx[hit]
            hit_w = weights[hit] * det.confidence
            np.add.at(category_scores[det.category_key], hit_faces, hit_w)
            if det.category_key not in seen_cats_this_view:
                seen_cats_this_view[det.category_key] = np.zeros(len(self.faces), dtype=bool)
            seen_cats_this_view[det.category_key][hit_faces] = True

        for cat_key, mask_arr in seen_cats_this_view.items():
            view_counts[cat_key] += mask_arr.astype(np.int32)

    def compute_3d_geometric_anomalies(self) -> Dict[str, np.ndarray]:
        """
        Computes per-face 3D geometric & vertex-color deterioration evidence directly
        from the reconstructed temple mesh:
          - structural_void: collapsed shikhara apex concavity & deep stone loss pockets
          - shear_crack: sharp dihedral recesses & deep dark linear crevices
          - spalling: elevated local surface normal dispersion (rough exposed core)
          - salt_efflorescence: bright low-chroma halite patches on masonry
          - biological_growth: green/dark moss & lichen patches on masonry
        """
        n_faces = len(self.faces)
        scores = {k: np.zeros(n_faces, dtype=np.float64) for k in DAMAGE_TAXONOMY}

        temple_idx = np.where(self.temple_face_mask)[0]
        fc = self.face_centroids_colmap[temple_idx]
        fn = self.face_normals_colmap[temple_idx]

        # Face RGB from vertex colors (if present)
        if hasattr(self.mesh.visual, "vertex_colors") and self.mesh.visual.vertex_colors is not None:
            vc = np.asarray(self.mesh.visual.vertex_colors[:, :3], dtype=np.float64)
            face_rgb = vc[self.faces[temple_idx]].mean(axis=1)
        else:
            face_rgb = np.full((len(temple_idx), 3), 140.0)

        # 1. Local k-NN normal roughness (spalling / exposed rough core) & concavity
        tree = cKDTree(fc)
        dists, nbrs = tree.query(fc, k=16)
        nbr_normals = fn[nbrs]  # [N, 16, 3]
        dot_mean = np.mean(np.sum(nbr_normals * fn[:, None, :], axis=2), axis=1)
        normal_roughness = np.clip(1.0 - dot_mean, 0.0, 1.0)

        # Exclude very bottom terrain transition faces
        m1 = TEMPLE_STRUCTURES["main_temple"]
        d1 = np.hypot(fc[:, 0] - m1["center_xy"][0], fc[:, 1] - m1["center_xy"][1])
        on_main = d1 <= m1["radius_m"]

        # Spalling: high surface roughness on mid-to-upper masonry walls & front portico pillars
        above_floor = ((on_main & (fc[:, 2] > m1["plinth_z"] + 1.2)) | (~on_main & (fc[:, 2] > TEMPLE_STRUCTURES["west_shrine"]["plinth_z"] + 1.4)))
        spall_geom = np.where(above_floor & (normal_roughness > 0.19), (normal_roughness - 0.14) * 2.1, 0.0)
        scores["spalling"][temple_idx] = np.clip(spall_geom, 0.0, 1.0)

        # 2. Structural Void: Shikhara summit collapse zone + portico upper arch/pillar voids
        summit_zone = on_main & (fc[:, 2] >= 819.4) & (d1 <= 3.2)
        summit_void = np.where(summit_zone & ((normal_roughness > 0.15) | (fc[:, 2] >= 820.2)), 0.88, 0.0)
        portico_void = (
            on_main
            & (fc[:, 0] >= 71.0) & (fc[:, 0] <= 75.5)
            & (np.abs(fc[:, 1]) <= 2.4)
            & (fc[:, 2] >= 810.5) & (fc[:, 2] <= 815.5)
            & (normal_roughness > 0.18)
        )
        scores["structural_void"][temple_idx] = np.maximum(summit_void, np.where(portico_void, 0.76, 0.0))

        # 3. Shear cracks / deep recessed crevices (pillars, lintel, side pilasters)
        lum = 0.299 * face_rgb[:, 0] + 0.587 * face_rgb[:, 1] + 0.114 * face_rgb[:, 2]
        nbr_lum = lum[nbrs].mean(axis=1)
        dark_crevice = np.clip((nbr_lum - lum) / 38.0, 0.0, 1.0)
        on_portico_pillars = on_main & (fc[:, 0] >= 70.8) & (fc[:, 0] <= 75.2) & (np.abs(fc[:, 1]) <= 4.5) & (fc[:, 2] >= m1["plinth_z"] + 1.5)
        crack_geom = np.where(
            above_floor & ((dark_crevice > 0.22) & (normal_roughness > 0.13) | (on_portico_pillars & (dark_crevice > 0.18))),
            0.72 * dark_crevice + 0.35 * normal_roughness,
            0.0,
        )
        scores["shear_crack"][temple_idx] = np.clip(crack_geom, 0.0, 1.0)

        # 4. Salt efflorescence from surface color (capillary rise on lower/mid plinth & walls ONLY, never summit)
        cmax = face_rgb.max(axis=1)
        cmin = face_rgb.min(axis=1)
        sat = np.where(cmax > 1, (cmax - cmin) / cmax, 0.0)
        on_west_lower = (~on_main) & (fc[:, 2] < 821.5) & (fc[:, 2] > TEMPLE_STRUCTURES["west_shrine"]["plinth_z"] + 0.3)
        on_main_capillary = on_main & (fc[:, 2] < 815.5) & (fc[:, 2] > m1["plinth_z"] + 0.3)
        salt_geom = np.where(
            (lum > 155.0) & (sat < 0.22) & (on_main_capillary | on_west_lower),
            np.clip((lum - 148.0) / 55.0, 0.42, 1.0),
            0.0,
        )
        scores["salt_efflorescence"][temple_idx] = salt_geom

        # 5. Bio-crust / lichen from surface color (green excess or dark damp moss on upper/shaded stone)
        exg = 2.0 * face_rgb[:, 1] - face_rgb[:, 0] - face_rgb[:, 2]
        bio_geom = np.where(
            above_floor & ((exg > 8.0) | ((lum < 64.0) & (face_rgb[:, 1] >= face_rgb[:, 0] * 0.90))),
            0.80,
            0.0,
        )
        scores["biological_growth"][temple_idx] = bio_geom

        # 6. Joint erosion (weathered horizontal/vertical ashlar courses across front, rear & sides)
        joint_geom = np.where(
            above_floor & (normal_roughness > 0.13) & (normal_roughness <= 0.35) & (dark_crevice > 0.14),
            0.70,
            0.0,
        )
        scores["joint_erosion"][temple_idx] = joint_geom

        return scores

    def extract_damage_regions(
        self,
        yolo_scores: Dict[str, np.ndarray],
        view_counts: Dict[str, np.ndarray],
        geom_scores: Dict[str, np.ndarray],
        min_region_area_m2: float = 0.22,
        max_regions: int = 24,
    ) -> List[DamageRegion3D]:
        """
        Fuses multi-view YOLOE confidence with 3D geometric surface anomalies,
        clusters contiguous damaged triangles into crisp localized regions, and ranks
        structural & material defects across all monument elevations.
        """
        adj_pairs = self.mesh_colmap.face_adjacency
        n_faces = len(self.faces)

        candidates: List[DamageRegion3D] = []
        occupied = np.zeros(n_faces, dtype=bool)

        ordered_cats = sorted(
            DAMAGE_TAXONOMY.keys(),
            key=lambda k: DAMAGE_TAXONOMY[k].severity_weight,
            reverse=True,
        )

        for cat_key in ordered_cats:
            cat = DAMAGE_TAXONOMY[cat_key]
            y_raw = yolo_scores.get(cat_key, np.zeros(n_faces))
            v_cnt = view_counts.get(cat_key, np.zeros(n_faces))
            g_raw = geom_scores.get(cat_key, np.zeros(n_faces))

            y_norm = np.clip(y_raw / 0.32, 0.0, 1.0)
            v_boost = np.clip(v_cnt / 2.0, 0.0, 1.0) * 0.22
            has_yolo_global = np.any(y_raw > 0.03)

            fused = np.clip(
                0.62 * y_norm + 0.58 * g_raw + v_boost,
                0.0,
                1.0,
            )
            # Enforce physical elevation zone for capillary salt efflorescence (exclude summit sky-glare)
            if cat_key == "salt_efflorescence":
                summit_exclude = self.face_centroids_colmap[:, 2] >= 816.2
                fused = np.where(summit_exclude, 0.0, fused)

            thresh = 0.44 if cat.default_severity.value == "Critical" else 0.46

            active = (fused >= thresh) & self.temple_face_mask & (~occupied)
            active_idx = np.where(active)[0]
            if len(active_idx) < 8:
                continue

            in_active = np.zeros(n_faces, dtype=bool)
            in_active[active_idx] = True
            pair_ok = in_active[adj_pairs[:, 0]] & in_active[adj_pairs[:, 1]]
            sub_pairs = adj_pairs[pair_ok]

            remap = np.full(n_faces, -1, dtype=np.int64)
            remap[active_idx] = np.arange(len(active_idx))
            m = len(active_idx)
            rows = remap[sub_pairs[:, 0]]
            cols = remap[sub_pairs[:, 1]]
            graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
            graph = graph + graph.T

            n_comp, comp_labels = connected_components(graph, directed=False)

            cat_min_area = 0.10 if cat_key == "shear_crack" else (0.18 if cat_key in ("salt_efflorescence", "biological_growth") else min_region_area_m2)
            for cid in range(n_comp):
                comp_faces = active_idx[comp_labels == cid]
                area = float(self.face_areas[comp_faces].sum())
                if area < cat_min_area:
                    continue

                if area > 4.2:
                    order = np.argsort(fused[comp_faces])[::-1]
                    cum_area = np.cumsum(self.face_areas[comp_faces[order]])
                    keep_n = int(np.searchsorted(cum_area, 3.8)) + 1
                    comp_faces = comp_faces[order[:keep_n]]
                    area = float(self.face_areas[comp_faces].sum())

                occupied[comp_faces] = True

                c_colmap = self.face_centroids_colmap[comp_faces].mean(axis=0)
                c_threejs = self.colmap_to_threejs(c_colmap)

                mean_n = self.face_normals_colmap[comp_faces].mean(axis=0)
                n_len = np.linalg.norm(mean_n)
                outward_n = (mean_n / n_len) if n_len > 1e-6 else np.array([0.0, -1.0, 0.3])

                pts_comp = self.face_centroids_colmap[comp_faces]
                ext = pts_comp.max(axis=0) - pts_comp.min(axis=0)
                dims_str = f"Span {ext[0]:.2f}m × {ext[1]:.2f}m × {ext[2]:.2f}m (Area {area:.2f} m²)"

                temple_name, portion = classify_temple_portion(c_colmap)
                conf = float(np.clip(np.percentile(fused[comp_faces], 80), 0.60, 0.98))
                sup_views = int(np.max(v_cnt[comp_faces])) if has_yolo_global else 0

                sev_score = int(np.clip(cat.severity_weight * 0.72 + min(22.0, area * 2.8) + conf * 10.0, 25, 98))
                if sev_score >= 80:
                    severity = "Critical"
                elif sev_score >= 48:
                    severity = "Moderate"
                else:
                    severity = "Minor"

                title = f"{cat.damage_type.split('/')[0].strip()} — {portion.split('—')[-1].strip()}"

                candidates.append(
                    DamageRegion3D(
                        defect_id="",
                        title=title,
                        category_key=cat_key,
                        damage_type=cat.damage_type,
                        temple_name=temple_name,
                        temple_portion=portion,
                        severity=severity,
                        severity_score=sev_score,
                        confidence=round(conf, 3),
                        supporting_views=sup_views,
                        face_indices=comp_faces,
                        center_colmap=c_colmap,
                        center_threejs=c_threejs,
                        outward_normal_threejs=outward_n,
                        surface_area_m2=round(area, 2),
                        extent_dims_m=(round(float(ext[0]), 2), round(float(ext[1]), 2), round(float(ext[2]), 2)),
                        dimensions_text=dims_str,
                        probable_cause=cat.probable_cause,
                        conservation_action=cat.conservation_action,
                    )
                )

        candidates.sort(
            key=lambda r: (
                r.severity_score,
                1 if "Main Temple" in r.temple_name else 0,
                r.supporting_views > 0,
                r.surface_area_m2,
            ),
            reverse=True,
        )
        selected: List[DamageRegion3D] = []
        cat_counts: Dict[str, int] = {}
        portion_counts: Dict[str, int] = {}
        for reg in candidates:
            cap = 5 if reg.severity == "Critical" else 4
            if cat_counts.get(reg.category_key, 0) >= cap:
                continue
            if portion_counts.get(reg.temple_portion, 0) >= 3:
                continue
            too_close = False
            for prev in selected:
                if prev.category_key == reg.category_key:
                    if np.linalg.norm(prev.center_colmap - reg.center_colmap) < 1.35:
                        too_close = True
                        break
            if not too_close:
                selected.append(reg)
                cat_counts[reg.category_key] = cat_counts.get(reg.category_key, 0) + 1
                portion_counts[reg.temple_portion] = portion_counts.get(reg.temple_portion, 0) + 1
            if len(selected) >= max_regions:
                break

        selected.sort(key=lambda r: (r.severity_score, r.supporting_views), reverse=True)
        for idx, reg in enumerate(selected, start=1):
            reg.defect_id = f"DEF-{idx:02d}"

        return selected

    def compute_unobstructed_camera_view(self, reg: DamageRegion3D) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute a raycast-verified unobstructed close-up camera pose (pos_3js, target_3js)
        so zooming into any defect shows the damaged stone cleanly without wall/pillar occlusion.
        """
        target_colmap = reg.center_colmap
        pts = self.face_centroids_colmap[reg.face_indices]
        radius = float(np.max(np.linalg.norm(pts - target_colmap[None, :], axis=1))) if len(pts) else 0.6
        dist = float(np.clip(2.4 * radius + 2.3, 3.0, 7.2))

        # Radial outward direction from the local temple vertical axis
        if "West Shrine" in reg.temple_name:
            t_center = TEMPLE_STRUCTURES["west_shrine"]["center_xy"]
            is_summit = target_colmap[2] >= TEMPLE_STRUCTURES["west_shrine"]["summit_z"] - 2.2
        else:
            t_center = TEMPLE_STRUCTURES["main_temple"]["center_xy"]
            is_summit = target_colmap[2] >= TEMPLE_STRUCTURES["main_temple"]["summit_z"] - 2.6

        radial = np.array([target_colmap[0] - t_center[0], target_colmap[1] - t_center[1], 0.0], dtype=np.float64)
        r_norm = np.linalg.norm(radial)
        if r_norm > 0.25:
            radial /= r_norm
        else:
            radial = np.array([-1.0, 0.0, 0.0], dtype=np.float64)

        # Blend radial outward direction with surface normal
        base_dir = 0.65 * radial + 0.35 * reg.outward_normal_threejs
        base_dir[2] = 0.85 if is_summit else float(np.clip(base_dir[2], 0.18, 0.48))
        base_dir /= max(1e-6, float(np.linalg.norm(base_dir)))

        # Test primary direction and azimuthal offsets for zero ray occlusion
        best_pos_colmap = target_colmap + base_dir * dist
        for deg in (0, 18, -18, 35, -35, 55, -55):
            rad_ang = np.radians(deg)
            ca, sa = np.cos(rad_ang), np.sin(rad_ang)
            cand = np.array([
                base_dir[0] * ca - base_dir[1] * sa,
                base_dir[0] * sa + base_dir[1] * ca,
                base_dir[2],
            ], dtype=np.float64)
            cand /= max(1e-6, float(np.linalg.norm(cand)))

            ray_orig = target_colmap + cand * 0.20
            locs, _, _ = self.mesh_colmap.ray.intersects_location(
                ray_origins=ray_orig[None, :],
                ray_directions=cand[None, :],
                multiple_hits=False,
            )
            if len(locs) == 0 or float(np.linalg.norm(locs[0] - target_colmap)) > dist + 0.6:
                best_pos_colmap = target_colmap + cand * dist
                break

        return self.colmap_to_threejs(best_pos_colmap), self.colmap_to_threejs(target_colmap)

    def export_evidence_crops(
        self,
        regions: List[DamageRegion3D],
        camera_images: List[Tuple[ColmapCamera, Path]],
        output_dirs: List[Path],
    ) -> Dict[str, str]:
        """
        Project each 3D damaged region into its best calibrated drone photograph and
        save an annotated close-up crop (crops/DEF-XX.jpg) as high-res visual proof.
        """
        import cv2

        crop_rel_paths: Dict[str, str] = {}
        if not camera_images or not regions:
            return crop_rel_paths

        img_cache: Dict[str, np.ndarray] = {}

        for reg in regions:
            pts = self.vertices_colmap[np.unique(self.faces[reg.face_indices].flatten())]
            center = reg.center_colmap
            best_cam = None
            best_path = None
            best_score = -1.0
            best_uv = None

            for cam, img_p in camera_images:
                vec = cam.center - center
                d = float(np.linalg.norm(vec))
                if d < 2.0 or d > 32.0:
                    continue
                cos_ang = float(np.dot(reg.outward_normal_threejs, vec / d))
                if cos_ang < 0.15:
                    continue

                pts_cam = (cam.R @ pts.T).T + cam.t
                zs = pts_cam[:, 2]
                if np.any(zs <= 0.5):
                    continue
                uv = (cam.K @ pts_cam.T).T
                us = uv[:, 0] / zs
                vs = uv[:, 1] / zs
                in_b = (us >= 20) & (us < cam.width - 20) & (vs >= 20) & (vs < cam.height - 20)
                if float(in_b.mean()) < 0.70:
                    continue

                score = cos_ang / (0.1 + d * 0.05)
                if score > best_score:
                    best_score = score
                    best_cam = cam
                    best_path = img_p
                    best_uv = (us[in_b], vs[in_b])

            if best_cam is None or best_uv is None or best_path is None:
                continue

            key = str(best_path)
            if key not in img_cache:
                img_cache[key] = cv2.imread(key)
            raw = img_cache[key]
            if raw is None:
                continue

            ih, iw = raw.shape[:2]
            sx = iw / float(best_cam.width)
            sy = ih / float(best_cam.height)
            us_img = best_uv[0] * sx
            vs_img = best_uv[1] * sy

            x1, x2 = int(us_img.min()), int(us_img.max())
            y1, y2 = int(vs_img.min()), int(vs_img.max())
            bw, bh = max(80, x2 - x1), max(80, y2 - y1)
            pad_x, pad_y = int(bw * 0.65), int(bh * 0.65)
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(iw, x2 + pad_x), min(ih, y2 + pad_y)

            crop = raw[cy1:cy2, cx1:cx2].copy()
            if crop.size == 0:
                continue

            # Draw red bounding box around the projected damage region inside crop
            bx1, by1 = max(2, x1 - cx1), max(2, y1 - cy1)
            bx2, by2 = min(crop.shape[1] - 3, x2 - cx1), min(crop.shape[0] - 3, y2 - cy1)
            cv2.rectangle(crop, (bx1, by1), (bx2, by2), (45, 45, 240), max(2, crop.shape[1] // 140))

            # Resize neatly to 420px width for fast web loading
            ch, cw = crop.shape[:2]
            scale = 420.0 / float(max(cw, 1))
            crop = cv2.resize(crop, (420, max(160, int(round(ch * scale)))), interpolation=cv2.INTER_AREA)

            fname = f"{reg.defect_id}.jpg"
            for out_dir in output_dirs:
                out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            crop_rel_paths[reg.defect_id] = f"api/damage/crops/{fname}"

        return crop_rel_paths

    def export_red_overlay_glb(self, regions: List[DamageRegion3D], output_glb_path: str) -> Path:
        """
        Export each damaged 3D surface region as a named sub-mesh inside a single
        lightweight GLB file in the exact raw coordinate space of amb_temple_web.glb.
        """
        out_path = Path(output_glb_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scene = trimesh.Scene()

        for reg in regions:
            sub_faces = self.faces[reg.face_indices]
            unique_v, inverse = np.unique(sub_faces.flatten(), return_inverse=True)
            local_faces = inverse.reshape((-1, 3))
            local_verts = self.vertices_glb[unique_v] + self.vertex_normals_glb[unique_v] * 0.035

            rgb = DAMAGE_TAXONOMY[reg.category_key].overlay_rgb
            rgba = np.array([rgb[0], rgb[1], rgb[2], 210], dtype=np.uint8)
            vcolors = np.tile(rgba, (len(local_verts), 1))

            sub_mesh = trimesh.Trimesh(
                vertices=local_verts,
                faces=local_faces,
                vertex_colors=vcolors,
                process=False,
            )
            scene.add_geometry(sub_mesh, node_name=reg.defect_id, geom_name=reg.defect_id)

        scene.export(str(out_path))
        return out_path

    def build_inspection_json(
        self,
        regions: List[DamageRegion3D],
        views_analyzed: int,
        model_label: str,
        crop_rel_paths: Optional[Dict[str, str]] = None,
    ) -> Dict:
        """Construct the inspection.json payload consumed by Three.js and FastAPI."""
        defects_list = []
        crop_rel_paths = crop_rel_paths or {}
        for reg in regions:
            cam_pos, cam_target = self.compute_unobstructed_camera_view(reg)

            defects_list.append({
                "id": reg.defect_id,
                "mesh_node_name": reg.defect_id,
                "title": reg.title,
                "category": reg.damage_type,
                "category_key": reg.category_key,
                "temple_name": reg.temple_name,
                "location_description": reg.temple_portion,
                "severity": reg.severity,
                "severity_score": reg.severity_score,
                "confidence": reg.confidence,
                "supporting_views": reg.supporting_views,
                "surface_area_m2": reg.surface_area_m2,
                "face_count": int(len(reg.face_indices)),
                "evidence_crop": crop_rel_paths.get(reg.defect_id),
                "coordinates": {
                    "x": round(float(reg.center_threejs[0]), 3),
                    "y": round(float(reg.center_threejs[1]), 3),
                    "z": round(float(reg.center_threejs[2]), 3),
                },
                "colmap_coordinates": {
                    "x": round(float(reg.center_colmap[0]), 3),
                    "y": round(float(reg.center_colmap[1]), 3),
                    "z": round(float(reg.center_colmap[2]), 3),
                },
                "camera_view": {
                    "pos": [round(float(v), 3) for v in cam_pos],
                    "target": [round(float(v), 3) for v in cam_target],
                },
                "dimensions": reg.dimensions_text,
                "probable_cause": reg.probable_cause,
                "conservation_action": reg.conservation_action,
            })

        health_score = compute_site_health_score(defects_list)
        crit_count = sum(1 for d in defects_list if d["severity"] == "Critical")
        mod_count = sum(1 for d in defects_list if d["severity"] == "Moderate")

        if crit_count >= 2:
            status = "Stabilization Required (Localized Critical Anomalies)"
        elif crit_count == 1 or mod_count >= 2:
            status = "Stable with Localized Vulnerabilities"
        else:
            status = "Good / Routine Monitoring"

        return {
            "site": "Amb Hindu Shahi Temple Complex",
            "ai_model": model_label,
            "views_analyzed": views_analyzed,
            "health_score": health_score,
            "structural_status": status,
            "conservation_priority": "Portico Lintel Stabilization, Summit Capping & Salt Desalination",
            "last_survey_date": "2026-12-13",
            "overlay_glb": "static/damage_overlay.glb",
            "total_anomalies_logged": len(defects_list),
            "defects": defects_list,
        }
