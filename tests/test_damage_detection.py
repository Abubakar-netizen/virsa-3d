import json
import sys
from pathlib import Path
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.damage_detection.taxonomy import (
    DAMAGE_TAXONOMY,
    classify_temple_portion,
    compute_site_health_score,
    map_yolo_prompt_to_category,
)
from src.damage_detection.yolo_detector import YoloDamageDetector
from src.damage_detection.mesh_projector import MeshDamageProjector


def test_taxonomy_mapping():
    assert map_yolo_prompt_to_category("wall crack") == "shear_crack"
    assert map_yolo_prompt_to_category("collapsed stone roof") == "structural_void"
    assert map_yolo_prompt_to_category("moss on stone") == "biological_growth"
    assert map_yolo_prompt_to_category("white salt stain on stone") == "salt_efflorescence"
    assert map_yolo_prompt_to_category("eroded stone") == "spalling"
    assert len(DAMAGE_TAXONOMY) == 6


def test_temple_portion_classification():
    temple, portion = classify_temple_portion(np.array([75.0, 0.2, 820.5]))
    assert "Main Temple" in temple
    assert "Summit" in portion

    temple2, portion2 = classify_temple_portion(np.array([72.5, 0.0, 812.0]))
    assert "Main Temple" in temple2
    assert "Portico" in portion2

    west_t, west_p = classify_temple_portion(np.array([-15.0, 2.0, 824.5]))
    assert "West Shrine" in west_t
    assert "Shikhara" in west_p


def test_health_score_bounds():
    assert compute_site_health_score([]) == 96
    score = compute_site_health_score([
        {"severity": "Critical", "surface_area_m2": 5.0},
        {"severity": "Moderate", "surface_area_m2": 2.0},
    ])
    assert 35 <= score <= 95


def test_spectral_anomaly_detector():
    # Synthetic sandstone image with dark vertical crack + white salt patch + green moss
    img = np.full((240, 240, 3), (110, 130, 155), dtype=np.uint8)
    img[30:200, 118:123] = (20, 20, 22)     # Dark linear crack
    img[160:210, 20:70] = (225, 225, 225)   # Salt efflorescence
    img[30:80, 160:210] = (40, 130, 45)     # Lichen / bio-crust

    det = YoloDamageDetector()
    anomalies = det.detect_spectral_stone_anomalies(img)
    cats = {a.category_key for a in anomalies}
    assert "shear_crack" in cats
    assert "salt_efflorescence" in cats
    assert "biological_growth" in cats


def test_exported_overlay_and_inspection_sync():
    for base in [REPO_ROOT / "docs", REPO_ROOT / "src" / "web"]:
        json_path = base / "api" / "damage" / "inspection.json"
        glb_path = base / "static" / "damage_overlay.glb"
        assert json_path.exists(), f"Missing {json_path}"
        assert glb_path.exists(), f"Missing {glb_path}"

        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["total_anomalies_logged"] == len(data["defects"])
        assert data["total_anomalies_logged"] >= 1

        scene = trimesh.load(str(glb_path))
        geom_names = set(scene.geometry.keys())
        for d in data["defects"]:
            assert d["mesh_node_name"] in geom_names
            assert d["severity"] in ("Critical", "Moderate", "Minor")
            assert d["location_description"]
            assert d["category"]


def test_fastapi_damage_endpoints():
    from fastapi.testclient import TestClient
    from src.api.main import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200

    r_insp = client.get("/api/damage/inspection")
    assert r_insp.status_code == 200
    assert len(r_insp.json()["defects"]) >= 1

    r_ov = client.get("/api/damage/overlay")
    assert r_ov.status_code == 200
    assert len(r_ov.content) > 1000

    r_tax = client.get("/api/damage/taxonomy")
    assert r_tax.status_code == 200
    assert "shear_crack" in r_tax.json()


if __name__ == "__main__":
    test_taxonomy_mapping()
    test_temple_portion_classification()
    test_health_score_bounds()
    test_spectral_anomaly_detector()
    test_exported_overlay_and_inspection_sync()
    test_fastapi_damage_endpoints()
    print("All damage detection tests passed successfully!")
