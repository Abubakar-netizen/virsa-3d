"""
Heritage Structural Damage Taxonomy & Architectural Zone Classification.
Aligned with ICOMOS-ISCS stone deterioration terminology for the Amb Hindu Shahi
Temple Complex (Salt Range, Punjab, Pakistan).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class SeverityLevel(str, Enum):
    CRITICAL = "Critical"
    MODERATE = "Moderate"
    MINOR = "Minor"


@dataclass(frozen=True)
class DamageCategory:
    key: str
    damage_type: str
    default_severity: SeverityLevel
    severity_weight: int
    overlay_rgb: Tuple[int, int, int]
    yolo_prompts: Tuple[str, ...]
    probable_cause: str
    conservation_action: str


DAMAGE_TAXONOMY: Dict[str, DamageCategory] = {
    "structural_void": DamageCategory(
        key="structural_void",
        damage_type="Structural Void / Superstructure Failure",
        default_severity=SeverityLevel.CRITICAL,
        severity_weight=95,
        overlay_rgb=(239, 35, 35),
        yolo_prompts=(
            "collapsed stone roof",
            "structural cavity",
            "missing stone blocks",
            "deep hole in stone wall",
            "damaged stone arch",
        ),
        probable_cause="Historical seismic shaking, loss of crowning amalaka/lantern courses, and missing timber ties",
        conservation_action="Install non-invasive titanium internal tie anchors, lime-pozzolan stabilization, and weatherproof capping",
    ),
    "shear_crack": DamageCategory(
        key="shear_crack",
        damage_type="Masonry Shear Crack / Fissure",
        default_severity=SeverityLevel.CRITICAL,
        severity_weight=88,
        overlay_rgb=(220, 20, 40),
        yolo_prompts=(
            "wall crack",
            "stone crack",
            "vertical crack on pillar",
            "structural fissure",
            "fractured stone lintel",
            "cracked stone column",
        ),
        probable_cause="Differential overburden stress from upper shikhara load and thermal expansion cycling",
        conservation_action="Inject hydraulic lime (NHL 3.5) micro-grout and install concealed non-corrosive composite pins",
    ),
    "spalling": DamageCategory(
        key="spalling",
        damage_type="Material Spalling & Ashlar Delamination",
        default_severity=SeverityLevel.MODERATE,
        severity_weight=70,
        overlay_rgb=(239, 68, 68),
        yolo_prompts=(
            "eroded stone",
            "spalling stone",
            "damaged masonry",
            "crumbling sandstone",
            "damaged stone pillar",
            "broken stone facade",
        ),
        probable_cause="Salt-crystallization pressure, freeze-thaw fatigue, and abrasive Salt Range wind erosion",
        conservation_action="Desalination poulticing followed by compatible lime-sandstone sacrificial consolidation",
    ),
    "joint_erosion": DamageCategory(
        key="joint_erosion",
        damage_type="Joint Erosion / Mortar Depletion",
        default_severity=SeverityLevel.MODERATE,
        severity_weight=58,
        overlay_rgb=(248, 80, 60),
        yolo_prompts=("open brick joints", "eroded mortar", "weathered stone wall", "damaged brick"),
        probable_cause="Intense monsoon runoff leaching bedding mortar and fine stone particles from dry ashlar courses",
        conservation_action="Deep joint cleaning and repointing with natural hydraulic lime (NHL 3.5) matched aggregate",
    ),
    "salt_efflorescence": DamageCategory(
        key="salt_efflorescence",
        damage_type="Salt Sub-Efflorescence & Mineral Crust",
        default_severity=SeverityLevel.MODERATE,
        severity_weight=54,
        overlay_rgb=(244, 63, 94),
        yolo_prompts=("white salt stain on stone", "efflorescence on wall", "mineral crust on masonry"),
        probable_cause="Capillary moisture transport drawing dissolved Salt Range halite and gypsum salts to the surface",
        conservation_action="Install perimeter capillary drainage control and apply cellulose-pulp desalination poultices",
    ),
    "biological_growth": DamageCategory(
        key="biological_growth",
        damage_type="Bio-Crust & Lichen Colonization",
        default_severity=SeverityLevel.MINOR,
        severity_weight=34,
        overlay_rgb=(251, 113, 60),
        yolo_prompts=("moss on stone", "lichen on wall", "vegetation growing on stone", "dark mold on brick"),
        probable_cause="Seasonal humidity retention in shaded vertical pilaster flutes and horizontal ledges",
        conservation_action="Gentle soft-bristle dry removal and low-toxicity quaternary ammonium biocidal treatment",
    ),
}

# Canonical Temple Structures in COLMAP world coordinates (meters)
TEMPLE_STRUCTURES = {
    "main_temple": {
        "label": "Main Temple (Temple 1)",
        "center_xy": np.array([76.53, 0.21], dtype=np.float64),
        "radius_m": 7.6,
        "plinth_z": 804.6,
        "base_wall_z": 807.2,
        "summit_z": 821.73,
    },
    "west_shrine": {
        "label": "West Shrine (Temple 2)",
        "center_xy": np.array([-15.20, 2.20], dtype=np.float64),
        "radius_m": 5.5,
        "plinth_z": 813.8,
        "base_wall_z": 815.6,
        "summit_z": 825.66,
    },
}


def map_yolo_prompt_to_category(prompt_label: str) -> str:
    """Map an open-vocabulary or custom YOLO class label to a canonical taxonomy key."""
    lbl = prompt_label.strip().lower()
    for key, cat in DAMAGE_TAXONOMY.items():
        if lbl == key or lbl in [p.lower() for p in cat.yolo_prompts]:
            return key
    if any(w in lbl for w in ("crack", "fissure", "fracture", "split")):
        return "shear_crack"
    if any(w in lbl for w in ("cavity", "hole", "void", "collapse", "missing")):
        return "structural_void"
    if any(w in lbl for w in ("moss", "lichen", "plant", "vegetation", "mold", "algae")):
        return "biological_growth"
    if any(w in lbl for w in ("salt", "white", "efflorescence", "crust")):
        return "salt_efflorescence"
    if any(w in lbl for w in ("mortar", "joint")):
        return "joint_erosion"
    return "spalling"


def classify_temple_portion(colmap_xyz: np.ndarray) -> Tuple[str, str]:
    """
    Classify a 3D COLMAP coordinate [X, Y, Z] into (temple_name, architectural_portion).
    """
    x, y, z = float(colmap_xyz[0]), float(colmap_xyz[1]), float(colmap_xyz[2])

    # Determine closest temple structure
    d_main = np.hypot(x - TEMPLE_STRUCTURES["main_temple"]["center_xy"][0],
                      y - TEMPLE_STRUCTURES["main_temple"]["center_xy"][1])
    d_west = np.hypot(x - TEMPLE_STRUCTURES["west_shrine"]["center_xy"][0],
                      y - TEMPLE_STRUCTURES["west_shrine"]["center_xy"][1])

    if d_west < d_main and d_west <= TEMPLE_STRUCTURES["west_shrine"]["radius_m"] + 1.5:
        spec = TEMPLE_STRUCTURES["west_shrine"]
        rel_z = z - spec["plinth_z"]
        dx = x - spec["center_xy"][0]
        dy = y - spec["center_xy"][1]
        if rel_z >= 8.2:
            portion = "West Shrine — Upper Shikhara Crown"
        elif rel_z <= 2.2:
            portion = "West Shrine — Basal Plinth Terrace"
        elif dx < -1.0:
            portion = "West Shrine — Western Facade"
        elif dx > 1.0:
            portion = "West Shrine — Eastern Portico Facade"
        elif dy > 0:
            portion = "West Shrine — Northern Pilaster Wall"
        else:
            portion = "West Shrine — Southern Wall"
        return spec["label"], portion

    spec = TEMPLE_STRUCTURES["main_temple"]
    rel_z = z - spec["plinth_z"]
    dx = x - spec["center_xy"][0]
    dy = y - spec["center_xy"][1]
    horiz_r = np.hypot(dx, dy)

    if rel_z >= 12.8:
        portion = "Main Temple — Shikhara Summit (Amalaka Zone)"
    elif rel_z <= 2.8:
        if dx < -1.5:
            portion = "Main Temple — Western Portico Plinth & Steps"
        elif dy > 1.5:
            portion = "Main Temple — Northern Basal Plinth"
        elif dy < -1.5:
            portion = "Main Temple — Southern Basal Plinth"
        else:
            portion = "Main Temple — Basal Plinth Molding"
    elif dx < -1.8 and abs(dy) < 2.8 and rel_z < 10.5:
        if rel_z > 6.5:
            portion = "Main Temple — Trifoliate Portico Upper Lintel & Pediment"
        else:
            portion = "Main Temple — Sanctum Portico Entrance & Jambs"
    elif rel_z >= 8.5:
        if dy > 1.2:
            portion = "Main Temple — North-East Upper Shikhara Courses"
        elif dy < -1.2:
            portion = "Main Temple — South Upper Shikhara Courses"
        else:
            portion = "Main Temple — Upper Shikhara Superstructure"
    else:
        if abs(dy) >= abs(dx):
            portion = "Main Temple — North Fluted Pilasters" if dy > 0 else "Main Temple — South Carved Ashlar Flank"
        else:
            portion = "Main Temple — East Rear Elevation" if dx > 0 else "Main Temple — West Portico Pilasters"

    return spec["label"], portion


def compute_site_health_score(defects: List[Dict]) -> int:
    """Compute an overall 0-100 structural health index from detected anomalies."""
    if not defects:
        return 96
    penalty = 0.0
    for d in defects:
        sev = d.get("severity", "Moderate")
        area = float(d.get("surface_area_m2", 1.0))
        base = 5.5 if sev == "Critical" else (3.0 if sev == "Moderate" else 1.2)
        penalty += base * min(2.0, 0.7 + 0.2 * area)
    return int(max(35, min(95, round(100.0 - penalty))))
