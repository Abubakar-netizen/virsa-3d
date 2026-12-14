import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.measurement.metrology import MetrologyEngine, ScaleCalibration, format_length


def test_point_to_point_metrology():
    engine = MetrologyEngine(calibration=ScaleCalibration())
    res = engine.measure_points([[0.0, 0.0, 0.0], [3.0, 4.0, 12.0]], mode="point_to_point")
    assert abs(res.total_length_3d_m - 13.0) < 1e-4
    assert abs(res.horizontal_span_m - 5.0) < 1e-4
    assert abs(res.vertical_delta_m - 12.0) < 1e-4
    expected_slope = math.degrees(math.atan2(12.0, 5.0))
    assert abs(res.overall_slope_deg - expected_slope) < 0.05
    assert abs(res.uncertainty_cm - 2.84) < 1e-2


def test_polyline_and_polygon_area():
    engine = MetrologyEngine(calibration=ScaleCalibration())
    # 4m x 3m horizontal rectangle
    pts = [
        [0.0, 0.0, 10.0],
        [4.0, 0.0, 10.0],
        [4.0, 3.0, 10.0],
        [0.0, 3.0, 10.0],
    ]
    poly_res = engine.measure_points(pts, mode="polygon")
    assert abs(poly_res.total_length_3d_m - 14.0) < 1e-4
    assert poly_res.enclosed_area_xy_m2 is not None
    assert abs(poly_res.enclosed_area_xy_m2 - 12.0) < 1e-4
    assert len(poly_res.segments) == 4


def test_format_length_units():
    assert format_length(1.25, "m") == "1.250 m"
    assert format_length(1.25, "cm") == "125.00 cm"
    assert format_length(1.25, "mm") == "1250.0 mm"
    assert "'" in format_length(1.25, "ft")


def test_mesh_scale_and_benchmarks_sync():
    for base in [REPO_ROOT / "docs", REPO_ROOT / "src" / "web"]:
        bench_path = base / "api" / "measurement" / "benchmarks.json"
        assert bench_path.exists(), f"Missing {bench_path}"
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        assert data["calibration"]["meters_per_unit"] == 1.0
        assert len(data["benchmarks"]) >= 6
        bm1 = data["benchmarks"][0]
        # Main temple height should be ~13.5m vertical delta
        assert 13.0 <= bm1["result"]["vertical_delta_m"] <= 14.2


def test_fastapi_measurement_endpoints():
    from fastapi.testclient import TestClient
    from src.api.main import app

    client = TestClient(app)

    r_cal = client.get("/api/measurement/calibration")
    assert r_cal.status_code == 200
    assert r_cal.json()["meters_per_unit"] == 1.0

    r_bm = client.get("/api/measurement/benchmarks")
    assert r_bm.status_code == 200
    assert len(r_bm.json()["benchmarks"]) >= 6

    r_comp = client.post(
        "/api/measurement/compute",
        json={"points": [[10.0, 0.0, 5.0], [10.0, 3.0, 9.0]], "mode": "point_to_point", "snap_to_vertex": False},
    )
    assert r_comp.status_code == 200
    body = r_comp.json()
    assert abs(body["total_length_3d_m"] - 5.0) < 1e-4
    assert abs(body["horizontal_span_m"] - 3.0) < 1e-4
    assert abs(body["vertical_delta_m"] - 4.0) < 1e-4

    r_ai = client.get("/api/measurement/ai-components")
    assert r_ai.status_code == 200
    ai_body = r_ai.json()
    assert len(ai_body["ai_components"]) >= 4
    assert ai_body["gps_scale_verification"]["verified"] is True

    r_gps = client.get("/api/measurement/gps-audit")
    assert r_gps.status_code == 200
    assert r_gps.json()["matched_cameras"] >= 100

    # Verify a real segment on Main Temple using /api/measurement/verify
    bms = r_bm.json()["benchmarks"]
    bm1_pts = bms[0]["result"]["points_threejs"]
    r_ver = client.post(
        "/api/measurement/verify",
        json={"points": bm1_pts, "mode": "point_to_point", "snap_to_vertex": False},
    )
    assert r_ver.status_code == 200
    v_body = r_ver.json()
    assert v_body["photogrammetric_verification"]["verified_photogrammetric"] is True
    assert v_body["photogrammetric_verification"]["confirming_cameras_total"] >= 2

    bm3_pts = bms[2]["result"]["points_threejs"]
    r_ver3 = client.post(
        "/api/measurement/verify",
        json={"points": bm3_pts, "mode": "point_to_point", "snap_to_vertex": False},
    )
    assert r_ver3.status_code == 200
    assert r_ver3.json()["photogrammetric_verification"]["confirming_cameras_total"] >= 30


if __name__ == "__main__":
    test_point_to_point_metrology()
    test_polyline_and_polygon_area()
    test_format_length_units()
    test_mesh_scale_and_benchmarks_sync()
    test_fastapi_measurement_endpoints()
    print("All measurement metrology tests passed successfully!")
