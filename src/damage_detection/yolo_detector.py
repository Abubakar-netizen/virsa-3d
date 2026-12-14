"""
YOLOE + Spectral Stone Deterioration 2D Damage Detector.
Uses Ultralytics YOLOE-11s-seg (or custom fine-tuned YOLO weights) with SAHI-style
multi-scale tiling and heritage surface anomaly refinement (crack ridges, salt
efflorescence, biological crust) to extract pixel-accurate damage masks.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.damage_detection.taxonomy import DAMAGE_TAXONOMY, map_yolo_prompt_to_category

logger = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


@dataclass
class Detection2D:
    category_key: str
    damage_type: str
    raw_label: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    mask: np.ndarray  # [H, W] uint8 binary mask (0 or 1) at image working resolution
    source: str       # "yoloe_seg" | "custom_yolo" | "spectral_crack" | "spectral_salt" | "spectral_bio"


class YoloDamageDetector:
    """
    Hybrid AI Damage Detector combining Ultralytics YOLOE-11s-seg open-vocabulary
    instance segmentation with stone-masonry visual defect refinement.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.08,
        working_max_dim: int = 1920,
        use_tiling: bool = True,
        tile_grid: int = 3,
        device: Optional[str] = None,
    ):
        self.conf_threshold = conf_threshold
        self.working_max_dim = working_max_dim
        self.use_tiling = use_tiling
        self.tile_grid = tile_grid
        self.device = device

        if weights_path is not None:
            self.weights_path = Path(weights_path)
            self.is_custom_yolo = True
        else:
            self.weights_path = WEIGHTS_DIR / "yoloe-11s-seg.pt"
            self.is_custom_yolo = False

        self._model = None
        self._prompt_classes: List[str] = []
        for cat in DAMAGE_TAXONOMY.values():
            self._prompt_classes.extend(cat.yolo_prompts)

    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from ultralytics import YOLOE, YOLO
        from ultralytics.utils import SETTINGS

        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS["weights_dir"] = str(WEIGHTS_DIR)

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        model_ref = str(self.weights_path) if self.weights_path.exists() else self.weights_path.name

        if self.is_custom_yolo:
            logger.info("Loading custom YOLO damage weights: %s", model_ref)
            self._model = YOLO(model_ref)
        else:
            logger.info("Loading Ultralytics YOLOE open-vocabulary segmentation: %s", model_ref)
            self._model = YOLOE(model_ref)
            # Ensure MobileCLIP TorchScript asset resolves cleanly from WEIGHTS_DIR
            mobileclip_path = WEIGHTS_DIR / "mobileclip_blt.ts"
            import os
            orig_cwd = os.getcwd()
            try:
                if mobileclip_path.exists():
                    os.chdir(str(WEIGHTS_DIR))
                tpe = self._model.get_text_pe(self._prompt_classes)
                self._model.set_classes(self._prompt_classes, tpe)
            finally:
                os.chdir(orig_cwd)

    def _resize_to_working(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = img_bgr.shape[:2]
        scale = 1.0
        if max(h, w) > self.working_max_dim:
            scale = self.working_max_dim / float(max(h, w))
            nw, nh = int(round(w * scale)), int(round(h * scale))
            img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        return img_bgr, scale

    def _run_yolo_tile(
        self,
        tile_bgr: np.ndarray,
        offset_xy: Tuple[int, int],
        full_shape: Tuple[int, int],
        imgsz: int = 640,
    ) -> List[Detection2D]:
        fh, fw = full_shape
        ox, oy = offset_xy
        th, tw = tile_bgr.shape[:2]

        results = self._model.predict(
            tile_bgr,
            conf=self.conf_threshold,
            imgsz=imgsz,
            verbose=False,
            device=self.device,
        )

        detections: List[Detection2D] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            masks_data = r.masks.data.cpu().numpy() if r.masks is not None else None

            for idx, (cls_t, conf_t, box_t) in enumerate(zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)):
                raw_label = str(r.names[int(cls_t)])
                conf = float(conf_t)
                x1, y1, x2, y2 = [float(v) for v in box_t]

                # Filter out degenerate full-frame sky/background boxes (> 75% of tile)
                box_area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, tw * th))
                if box_area_ratio > 0.72:
                    continue

                cat_key = map_yolo_prompt_to_category(raw_label)
                cat = DAMAGE_TAXONOMY[cat_key]

                full_mask = np.zeros((fh, fw), dtype=np.uint8)
                if masks_data is not None and idx < len(masks_data):
                    m = cv2.resize(masks_data[idx].astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
                    tile_bin = (m > 0.45).astype(np.uint8)
                else:
                    tile_bin = np.zeros((th, tw), dtype=np.uint8)
                    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                    ix2, iy2 = min(tw, int(x2)), min(th, int(y2))
                    tile_bin[iy1:iy2, ix1:ix2] = 1

                full_mask[oy : oy + th, ox : ox + tw] = np.maximum(
                    full_mask[oy : oy + th, ox : ox + tw], tile_bin
                )

                detections.append(
                    Detection2D(
                        category_key=cat_key,
                        damage_type=cat.damage_type,
                        raw_label=raw_label,
                        confidence=conf,
                        bbox_xyxy=(x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                        mask=full_mask,
                        source="custom_yolo" if self.is_custom_yolo else "yoloe_seg",
                    )
                )
        return detections

    def detect_spectral_stone_anomalies(
        self,
        img_bgr: np.ndarray,
        structure_mask: Optional[np.ndarray] = None,
    ) -> List[Detection2D]:
        """
        Extracts fine-grained pixel masks inside the heritage structure for:
          1. Linear dark shear cracks / open ashlar joints (multi-scale black-hat)
          2. White salt sub-efflorescence deposits (Lab lightness + low chroma)
          3. Biological moss/lichen crust (Excess Green + dark mossy hue)
        These complement YOLOE regional detections with sub-centimeter mask boundaries.
        """
        h, w = img_bgr.shape[:2]
        if structure_mask is not None:
            valid = (structure_mask > 0).astype(np.uint8)
            # Erode slightly to avoid sky/ground boundary silhouettes
            valid = cv2.erode(valid, np.ones((7, 7), np.uint8), iterations=1)
        else:
            valid = np.ones((h, w), dtype=np.uint8)

        if int(valid.sum()) < 200:
            return []

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(img_bgr.astype(np.float32))

        anomalies: List[Detection2D] = []

        # 1. Deep linear crack / fissure detector (multi-scale black-hat + darkness)
        kernel_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_bh)
        crack_cand = ((blackhat > 28) & (gray < 95) & (valid > 0)).astype(np.uint8)
        crack_cand = cv2.morphologyEx(crack_cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        crack_cand = cv2.dilate(crack_cand, np.ones((3, 3), np.uint8), iterations=1)
        num_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(crack_cand)
        crack_mask = np.zeros((h, w), dtype=np.uint8)
        for cid in range(1, num_c):
            area = stats_c[cid, cv2.CC_STAT_AREA]
            cw, ch = stats_c[cid, cv2.CC_STAT_WIDTH], stats_c[cid, cv2.CC_STAT_HEIGHT]
            aspect = max(cw, ch) / float(max(1, min(cw, ch)))
            if area >= 45 and (aspect >= 1.9 or area >= 160):
                crack_mask[labels_c == cid] = 1

        if int(crack_mask.sum()) >= 120:
            ys, xs = np.where(crack_mask > 0)
            anomalies.append(
                Detection2D(
                    category_key="shear_crack",
                    damage_type=DAMAGE_TAXONOMY["shear_crack"].damage_type,
                    raw_label="morphological_crack_ridge",
                    confidence=0.76,
                    bbox_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    mask=crack_mask,
                    source="spectral_crack",
                )
            )

        # 2. Salt efflorescence (bright white/grayish crystalline deposits on warm sandstone)
        L_ch, A_ch, B_ch = cv2.split(lab)
        S_ch = hsv[:, :, 1]
        salt_cand = ((L_ch > 185) & (S_ch < 38) & (np.abs(B_ch.astype(np.int16) - 128) < 14) & (valid > 0)).astype(np.uint8)
        salt_cand = cv2.morphologyEx(salt_cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        salt_cand = cv2.morphologyEx(salt_cand, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if int(salt_cand.sum()) >= 200:
            ys, xs = np.where(salt_cand > 0)
            anomalies.append(
                Detection2D(
                    category_key="salt_efflorescence",
                    damage_type=DAMAGE_TAXONOMY["salt_efflorescence"].damage_type,
                    raw_label="halite_efflorescence_crust",
                    confidence=0.74,
                    bbox_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    mask=salt_cand,
                    source="spectral_salt",
                )
            )

        # 3. Biological crust & lichen (Excess Green Index + olive/moss hue on masonry)
        exg = 2.0 * g - r - b
        H_ch = hsv[:, :, 0]
        bio_cand = (
            (((exg > 16.0) & (H_ch >= 22) & (H_ch <= 85)) | ((gray < 48) & (H_ch >= 25) & (H_ch <= 90) & (S_ch > 28)))
            & (valid > 0)
        ).astype(np.uint8)
        bio_cand = cv2.morphologyEx(bio_cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if int(bio_cand.sum()) >= 180:
            ys, xs = np.where(bio_cand > 0)
            anomalies.append(
                Detection2D(
                    category_key="biological_growth",
                    damage_type=DAMAGE_TAXONOMY["biological_growth"].damage_type,
                    raw_label="lichen_biocrust_colonization",
                    confidence=0.72,
                    bbox_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    mask=bio_cand,
                    source="spectral_bio",
                )
            )

        return anomalies

    def detect_image(
        self,
        image_path: str,
        structure_mask: Optional[np.ndarray] = None,
        include_spectral: bool = True,
    ) -> Tuple[List[Detection2D], Tuple[int, int]]:
        """
        Run multi-scale YOLOE damage detection (plus optional stone spectral analysis)
        on a single image.

        Returns:
            (detections, (working_width, working_height))
        """
        self._ensure_model()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        work_bgr, _ = self._resize_to_working(img_bgr)
        wh, ww = work_bgr.shape[:2]

        if structure_mask is not None and structure_mask.shape[:2] != (wh, ww):
            structure_mask = cv2.resize(structure_mask.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST)

        detections: List[Detection2D] = []

        # Full-frame context pass
        detections.extend(self._run_yolo_tile(work_bgr, (0, 0), (wh, ww), imgsz=640))

        # Overlapping NxN tiles (default 3x3) for fine-grained cracks, pillar damage & erosion
        if self.use_tiling and max(wh, ww) >= 900:
            n = max(2, self.tile_grid)
            xs = np.linspace(0, ww, n + 1, dtype=int)
            ys = np.linspace(0, wh, n + 1, dtype=int)
            pad_x, pad_y = int(ww * 0.05), int(wh * 0.05)
            for gy in range(n):
                for gx in range(n):
                    x1 = max(0, int(xs[gx]) - pad_x)
                    y1 = max(0, int(ys[gy]) - pad_y)
                    x2 = min(ww, int(xs[gx + 1]) + pad_x)
                    y2 = min(wh, int(ys[gy + 1]) + pad_y)
                    crop = work_bgr[y1:y2, x1:x2]
                    detections.extend(self._run_yolo_tile(crop, (x1, y1), (wh, ww), imgsz=640))

        # Filter detections to structure mask if available
        if structure_mask is not None:
            filtered: List[Detection2D] = []
            for d in detections:
                overlap = int((d.mask & (structure_mask > 0)).sum())
                total = max(1, int(d.mask.sum()))
                if overlap / float(total) >= 0.25:
                    d.mask = d.mask & (structure_mask > 0).astype(np.uint8)
                    filtered.append(d)
            detections = filtered

        if include_spectral:
            detections.extend(self.detect_spectral_stone_anomalies(work_bgr, structure_mask=structure_mask))

        return detections, (ww, wh)
