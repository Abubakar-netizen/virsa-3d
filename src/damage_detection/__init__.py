"""
Virsa3D AI Damage Detection Module
Provides YOLOE-based heritage damage segmentation, multi-view calibrated 2D-to-3D
projection, 3D surface anomaly analysis, and interactive 3D red overlay generation.
"""

from src.damage_detection.taxonomy import (
    DAMAGE_TAXONOMY,
    DamageCategory,
    SeverityLevel,
    classify_temple_portion,
    compute_site_health_score,
    map_yolo_prompt_to_category,
)
from src.damage_detection.yolo_detector import Detection2D, YoloDamageDetector
from src.damage_detection.mesh_projector import MeshDamageProjector, DamageRegion3D
from src.damage_detection.pipeline import TempleDamagePipeline

__all__ = [
    "DAMAGE_TAXONOMY",
    "DamageCategory",
    "SeverityLevel",
    "classify_temple_portion",
    "compute_site_health_score",
    "map_yolo_prompt_to_category",
    "Detection2D",
    "YoloDamageDetector",
    "MeshDamageProjector",
    "DamageRegion3D",
    "TempleDamagePipeline",
]
