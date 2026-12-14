"""
End-to-End Temple Damage Detection Pipeline Orchestrator.
Runs Ultralytics YOLOE multi-view inference across calibrated drone images,
projects detections into 3D temple mesh coordinates, fuses with 3D geometric
surface anomalies, and exports inspection.json + damage_overlay.glb.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.damage_detection.taxonomy import DAMAGE_TAXONOMY, TEMPLE_STRUCTURES
from src.damage_detection.yolo_detector import YoloDamageDetector
from src.damage_detection.mesh_projector import MeshDamageProjector

logger = logging.getLogger(__name__)


class TempleDamagePipeline:
    """Orchestrates AI multi-view + 3D geometric damage detection for Virsa3D."""

    def __init__(
        self,
        repo_root: str = ".",
        mesh_rel_path: str = "docs/static/amb_temple_web.glb",
        sparse_rel_path: str = "stage_1_photogrammetry/aligned_cameras/sparse/0",
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.14,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.mesh_path = self.repo_root / mesh_rel_path
        self.sparse_dir = self.repo_root / sparse_rel_path
        self.detector = YoloDamageDetector(
            weights_path=weights_path,
            conf_threshold=conf_threshold,
            working_max_dim=1920,
            use_tiling=True,
            tile_grid=3,
        )
        self.projector = MeshDamageProjector(str(self.mesh_path))

    def _build_image_lookup(self) -> Tuple[Dict[str, Path], Dict[str, Path]]:
        """Index original full-frame photos (data/) separately from masked colmap_workspaces cutouts."""
        primary: Dict[str, Path] = {}
        fallback: Dict[str, Path] = {}
        valid_exts = {".jpg", ".jpeg", ".png"}
        for d in [self.repo_root / "data" / "processed" / "images", self.repo_root / "data"]:
            if not d.exists():
                continue
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in valid_exts:
                    primary[p.stem.lower()] = p
        fb_dir = self.repo_root / "colmap_workspaces" / "structure" / "images"
        if fb_dir.exists():
            for p in fb_dir.iterdir():
                if p.is_file() and p.suffix.lower() in valid_exts:
                    fallback[p.stem.lower()] = p
        return primary, fallback

    def _resolve_camera_image(
        self,
        cam_name: str,
        lookups: Tuple[Dict[str, Path], Dict[str, Path]],
    ) -> Optional[Path]:
        primary, fallback = lookups
        stem = Path(cam_name).stem.lower()
        base = stem.rsplit("_", 1)[0] if "_" in stem else stem
        for key in (stem, base):
            if key in primary:
                return primary[key]
        for key in (stem, base):
            if key in fallback:
                return fallback[key]
        return None

    def _select_diverse_cameras(self, cameras, max_views: int = 24):
        """
        Select an azimuthally & vertically diverse subset of non-duplicate calibrated
        cameras explicitly covering Front Portico/Pillars, Sides, Rear, Summit, and West Shrine.
        """
        lookup = self._build_image_lookup()
        t1_center = TEMPLE_STRUCTURES["main_temple"]["center_xy"]
        t2_center = TEMPLE_STRUCTURES["west_shrine"]["center_xy"]

        t1_bins: Dict[Tuple[int, int], Tuple[float, object, Path]] = {}
        t2_bins: Dict[int, Tuple[float, object, Path]] = {}
        front_pillar_cams: List[Tuple[float, object, Path]] = []
        rear_cams: List[Tuple[float, object, Path]] = []

        for cam in cameras:
            # Skip duplicate "- Copy" photos so every slot is a distinct angle
            if "copy" in cam.name.lower():
                continue
            img_path = self._resolve_camera_image(cam.name, lookup)
            if img_path is None:
                continue

            d1 = float(np.hypot(cam.center[0] - t1_center[0], cam.center[1] - t1_center[1]))
            d2 = float(np.hypot(cam.center[0] - t2_center[0], cam.center[1] - t2_center[1]))

            if d1 <= 26.0 and cam.name.lower().startswith("t1"):
                ang = int((np.degrees(np.arctan2(cam.center[1] - t1_center[1], cam.center[0] - t1_center[0])) + 180) // 30)  # 12 sectors (30 deg each)
                elev = 2 if cam.center[2] > 820.0 else (1 if cam.center[2] > 814.0 else 0)
                key = (ang, elev)
                score = abs(d1 - 12.5)
                if key not in t1_bins or score < t1_bins[key][0]:
                    t1_bins[key] = (score, cam, img_path)

                # Track close-up Front Portico / Pillar shots & Rear East wall shots explicitly
                if cam.name.lower().startswith(("t1_f", "t1-fullfront")) and cam.center[0] < 67.0:
                    front_pillar_cams.append((abs(d1 - 14.0), cam, img_path))
                elif cam.name.lower().startswith("t1_b") and cam.center[0] > 83.0:
                    rear_cams.append((abs(d1 - 15.0), cam, img_path))

            elif d2 <= 22.0 and cam.name.lower().startswith("t2"):
                ang = int((np.degrees(np.arctan2(cam.center[1] - t2_center[1], cam.center[0] - t2_center[0])) + 180) // 90)
                score = abs(d2 - 12.0)
                if ang not in t2_bins or score < t2_bins[ang][0]:
                    t2_bins[ang] = (score, cam, img_path)

        chosen_map: Dict[str, Tuple[object, Path]] = {}
        # Guarantee front portico/pillars and rear elevation coverage first
        for _, c, p in sorted(front_pillar_cams, key=lambda x: x[0])[:6]:
            chosen_map[c.name] = (c, p)
        for _, c, p in sorted(rear_cams, key=lambda x: x[0])[:4]:
            chosen_map[c.name] = (c, p)
        for _, c, p in sorted(t1_bins.values(), key=lambda x: x[0]):
            if len(chosen_map) >= max_views - min(4, len(t2_bins)):
                break
            chosen_map.setdefault(c.name, (c, p))
        for _, c, p in sorted(t2_bins.values(), key=lambda x: x[0]):
            if len(chosen_map) >= max_views:
                break
            chosen_map.setdefault(c.name, (c, p))

        selected = list(chosen_map.values())
        selected.sort(key=lambda item: item[0].name)
        return selected

    def run(
        self,
        max_views: int = 28,
        max_regions: int = 24,
        export_targets: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict:
        """
        Execute full multi-view YOLOE + 3D geometric damage detection and export
        `damage_overlay.glb` + `inspection.json`.
        """
        cameras = self.projector.load_colmap_cameras(str(self.sparse_dir))
        selected = self._select_diverse_cameras(cameras, max_views=max_views)
        logger.info("Selected %d diverse calibrated drone views out of %d", len(selected), len(cameras))

        n_faces = len(self.projector.faces)
        yolo_scores = {k: np.zeros(n_faces, dtype=np.float64) for k in DAMAGE_TAXONOMY}
        view_counts = {k: np.zeros(n_faces, dtype=np.int32) for k in DAMAGE_TAXONOMY}

        for idx, (cam, img_path) in enumerate(selected, start=1):
            print(f"[DamageAI {idx}/{len(selected)}] Analyzing {cam.name} ({img_path.name})...")
            # Determine image working size first via detector resize
            import cv2
            raw = cv2.imread(str(img_path))
            if raw is None:
                continue
            work_img, _ = self.detector._resize_to_working(raw)
            wh, ww = work_img.shape[:2]

            struct_mask, z_buf = self.projector.build_camera_temple_mask(cam, mask_size=(ww, wh))
            dets, img_sz = self.detector.detect_image(str(img_path), structure_mask=struct_mask, include_spectral=True)
            self.projector.accumulate_2d_detections(
                cam=cam,
                detections=dets,
                img_size=img_sz,
                z_buf=z_buf,
                category_scores=yolo_scores,
                view_counts=view_counts,
            )
            print(f"  -> {len(dets)} surface anomalies localized on temple mask")

        print("[DamageAI] Computing 3D mesh surface roughness, void concavity & fracture geometry...")
        geom_scores = self.projector.compute_3d_geometric_anomalies()

        regions = self.projector.extract_damage_regions(
            yolo_scores=yolo_scores,
            view_counts=view_counts,
            geom_scores=geom_scores,
            min_region_area_m2=0.22,
            max_regions=max_regions,
        )
        print(f"[DamageAI] Extracted {len(regions)} coherent 3D damaged temple regions.")

        if export_targets is None:
            export_targets = [
                ("docs/api/damage/inspection.json", "docs/static/damage_overlay.glb"),
                ("src/web/api/damage/inspection.json", "src/web/static/damage_overlay.glb"),
            ]

        crop_dirs = [self.repo_root / Path(j).parent / "crops" for j, _ in export_targets]
        crop_rel_paths = self.projector.export_evidence_crops(
            regions=regions,
            camera_images=selected,
            output_dirs=crop_dirs,
        )

        model_label = (
            "Custom YOLO + 3D Geometric Fusion"
            if self.detector.is_custom_yolo
            else "YOLOE-11s-seg (MobileCLIP 3x3 Tiled) + 3D Geometric Fusion"
        )
        payload = self.projector.build_inspection_json(
            regions=regions,
            views_analyzed=len(selected),
            model_label=model_label,
            crop_rel_paths=crop_rel_paths,
        )

        for json_rel, glb_rel in export_targets:
            json_path = self.repo_root / json_rel
            glb_path = self.repo_root / glb_rel
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            self.projector.export_red_overlay_glb(regions, str(glb_path))
            print(f"[DamageAI] Exported -> {json_rel} & {glb_rel}")

        return payload
