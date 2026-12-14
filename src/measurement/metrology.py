"""
3D Photogrammetric Metrology Engine for Virsa3D.
Computes exact 1:1 SI metric distances, vertical elevations, horizontal spans,
slope angles, polyline lengths, polygon areas, and M3C2-grounded error bounds.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import json
import math
import numpy as np


@dataclass(frozen=True)
class ScaleCalibration:
    """Photogrammetric metric calibration derived from Stage 1 Metashape bundle adjustment."""
    meters_per_unit: float = 1.000000
    gsd_mm_per_pixel: float = 2.10
    rms_reprojection_error_px: float = 0.455
    m3c2_mean_distance_cm: float = 5.18
    m3c2_lod95_cm: float = 2.84
    coordinate_system: str = "WGS 84 / UTM Zone 43N (Local Metric)"
    plinth_datum_asl_m: float = 805.08


@dataclass
class MeasurementSegment:
    index: int
    start_threejs: List[float]
    end_threejs: List[float]
    length_3d_m: float
    horizontal_xy_m: float
    vertical_dz_m: float
    slope_deg: float


@dataclass
class MeasurementResult:
    mode: str  # "point_to_point" | "polyline" | "polygon"
    point_count: int
    points_threejs: List[List[float]]
    points_colmap: List[List[float]]
    total_length_3d_m: float
    horizontal_span_m: float
    vertical_delta_m: float
    overall_slope_deg: float
    enclosed_area_xy_m2: Optional[float]
    uncertainty_cm: float
    segments: List[MeasurementSegment]

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["segments"] = [asdict(s) for s in self.segments]
        return data


def format_length(meters: float, unit: str = "m") -> str:
    """Format a metric length into m, cm, mm, or ft."""
    u = unit.lower()
    if u == "cm":
        return f"{meters * 100.0:.2f} cm"
    if u == "mm":
        return f"{meters * 1000.0:.1f} mm"
    if u == "ft":
        total_in = meters * 39.3700787
        feet = int(total_in // 12)
        inches = total_in - feet * 12
        return f"{feet}' {inches:.1f}\" ({meters * 3.28084:.2f} ft)"
    return f"{meters:.3f} m"


class MetrologyEngine:
    """
    Accurate 3D architectural metrology engine operating on the calibrated
    Amb Hindu Shahi Temple 3D mesh.
    """

    def __init__(
        self,
        calibration: Optional[ScaleCalibration] = None,
        mesh_path: Optional[str] = None,
    ):
        self.calibration = calibration or ScaleCalibration()
        self.mesh_path = Path(mesh_path) if mesh_path else None
        self._mesh = None
        self._vertices_colmap: Optional[np.ndarray] = None
        self._threejs_center_offset: Optional[np.ndarray] = None
        self._threejs_z_lift: float = 0.0

        if self.mesh_path and self.mesh_path.exists():
            self._load_mesh_transform()

    def _load_mesh_transform(self):
        import trimesh

        self._mesh = trimesh.load(str(self.mesh_path), force="mesh")
        v_glb = np.asarray(self._mesh.vertices, dtype=np.float64)
        self._vertices_colmap = np.column_stack([v_glb[:, 0], -v_glb[:, 2], v_glb[:, 1]])
        bmin = self._vertices_colmap.min(axis=0)
        bmax = self._vertices_colmap.max(axis=0)
        self._threejs_center_offset = (bmin + bmax) / 2.0
        self._threejs_z_lift = float((bmax[2] - bmin[2]) * 0.48)

    def colmap_to_threejs(self, pts_colmap: Sequence[float]) -> np.ndarray:
        """Convert COLMAP geodetic local metric [X, Y, Z] to Three.js world [X, Y, Z]."""
        arr = np.asarray(pts_colmap, dtype=np.float64)
        if self._threejs_center_offset is None:
            return arr.copy()
        out = arr - self._threejs_center_offset
        if out.ndim == 1:
            out[2] += self._threejs_z_lift
        else:
            out[:, 2] += self._threejs_z_lift
        return out

    def threejs_to_colmap(self, pts_threejs: Sequence[float]) -> np.ndarray:
        """Convert Three.js world [X, Y, Z] back to exact COLMAP metric [X, Y, Z_ASL]."""
        arr = np.asarray(pts_threejs, dtype=np.float64)
        if self._threejs_center_offset is None:
            return arr.copy()
        out = arr.copy()
        if out.ndim == 1:
            out[2] -= self._threejs_z_lift
        else:
            out[:, 2] -= self._threejs_z_lift
        return out + self._threejs_center_offset

    def snap_point_to_mesh(self, point_threejs: Sequence[float], max_snap_m: float = 0.25) -> np.ndarray:
        """Snap a 3D query point to the nearest authentic mesh vertex if within max_snap_m."""
        pt = np.asarray(point_threejs, dtype=np.float64)
        if self._vertices_colmap is None:
            return pt
        pt_col = self.threejs_to_colmap(pt)
        dists_sq = np.sum((self._vertices_colmap - pt_col[None, :]) ** 2, axis=1)
        best_idx = int(np.argmin(dists_sq))
        if math.sqrt(float(dists_sq[best_idx])) <= max_snap_m:
            return self.colmap_to_threejs(self._vertices_colmap[best_idx])
        return pt

    def measure_points(
        self,
        points_threejs: Sequence[Sequence[float]],
        mode: str = "polyline",
        snap_to_vertex: bool = False,
    ) -> MeasurementResult:
        """
        Compute exact 3D Euclidean length, horizontal span, vertical elevation delta,
        slope angle, optional polygon XY area, and M3C2 error bound.
        """
        if len(points_threejs) < 2:
            raise ValueError("At least 2 3D points are required to compute a measurement.")

        scale = self.calibration.meters_per_unit
        pts = [
            self.snap_point_to_mesh(p) if snap_to_vertex else np.asarray(p, dtype=np.float64)
            for p in points_threejs
        ]

        segments: List[MeasurementSegment] = []
        total_3d = 0.0
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            diff = (p2 - p1) * scale
            d3 = float(np.linalg.norm(diff))
            dxy = float(math.hypot(diff[0], diff[1]))
            dz = float(diff[2])
            slope = float(math.degrees(math.atan2(abs(dz), dxy))) if dxy > 1e-6 else (90.0 if abs(dz) > 1e-6 else 0.0)
            total_3d += d3
            segments.append(
                MeasurementSegment(
                    index=i + 1,
                    start_threejs=[round(float(v), 4) for v in p1],
                    end_threejs=[round(float(v), 4) for v in p2],
                    length_3d_m=round(d3, 4),
                    horizontal_xy_m=round(dxy, 4),
                    vertical_dz_m=round(dz, 4),
                    slope_deg=round(slope, 2),
                )
            )

        # If polygon mode with >= 3 points, close loop for perimeter + Shoelace XY area
        enclosed_area: Optional[float] = None
        if mode == "polygon" and len(pts) >= 3:
            p_last, p_first = pts[-1], pts[0]
            diff_close = (p_first - p_last) * scale
            d3_c = float(np.linalg.norm(diff_close))
            dxy_c = float(math.hypot(diff_close[0], diff_close[1]))
            dz_c = float(diff_close[2])
            slope_c = float(math.degrees(math.atan2(abs(dz_c), dxy_c))) if dxy_c > 1e-6 else 0.0
            total_3d += d3_c
            segments.append(
                MeasurementSegment(
                    index=len(pts),
                    start_threejs=[round(float(v), 4) for v in p_last],
                    end_threejs=[round(float(v), 4) for v in p_first],
                    length_3d_m=round(d3_c, 4),
                    horizontal_xy_m=round(dxy_c, 4),
                    vertical_dz_m=round(dz_c, 4),
                    slope_deg=round(slope_c, 2),
                )
            )
            xy = np.array([[p[0] * scale, p[1] * scale] for p in pts], dtype=np.float64)
            enclosed_area = round(
                0.5 * abs(float(np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))),
                4,
            )

        net_diff = (pts[-1] - pts[0]) * scale
        net_xy = float(math.hypot(net_diff[0], net_diff[1]))
        net_dz = float(net_diff[2])
        net_slope = float(math.degrees(math.atan2(abs(net_dz), net_xy))) if net_xy > 1e-6 else (90.0 if abs(net_dz) > 1e-6 else 0.0)

        # Propagated uncertainty: sqrt(N_segments) * M3C2 LoD95 (2.84 cm)
        uncertainty_cm = round(self.calibration.m3c2_lod95_cm * math.sqrt(max(1, len(segments))), 2)

        pts_3js_round = [[round(float(v), 4) for v in p] for p in pts]
        pts_col_round = [[round(float(v), 4) for v in self.threejs_to_colmap(p)] for p in pts]

        return MeasurementResult(
            mode=mode,
            point_count=len(pts),
            points_threejs=pts_3js_round,
            points_colmap=pts_col_round,
            total_length_3d_m=round(total_3d, 4),
            horizontal_span_m=round(net_xy, 4),
            vertical_delta_m=round(net_dz, 4),
            overall_slope_deg=round(net_slope, 2),
            enclosed_area_xy_m2=enclosed_area,
            uncertainty_cm=uncertainty_cm,
            segments=segments,
        )

    def generate_architectural_benchmarks(self) -> Dict:
        """
        Compute authentic architectural dimensions directly from the 3D temple mesh
        vertices for instant researcher verification and one-click presets.
        """
        if self._vertices_colmap is None:
            raise RuntimeError("Mesh path must be provided to compute architectural benchmarks.")

        vc = self._vertices_colmap

        def _closest_vertex_colmap(target_xyz: Sequence[float]) -> np.ndarray:
            t = np.asarray(target_xyz, dtype=np.float64)
            idx = int(np.argmin(np.sum((vc - t[None, :]) ** 2, axis=1)))
            return vc[idx]

        # 1. Main Temple Shikhara Total Height (Basal Plinth Floor -> Summit Apex)
        d_main = np.hypot(vc[:, 0] - 76.53, vc[:, 1] - 0.21)
        main_tower = vc[d_main < 6.0]
        apex_col = main_tower[int(np.argmax(main_tower[:, 2]))]
        # Basal plinth entrance threshold directly below portico
        plinth_base_col = _closest_vertex_colmap([71.2, 0.0, 808.2])
        height_res = self.measure_points(
            [self.colmap_to_threejs(plinth_base_col), self.colmap_to_threejs(apex_col)],
            mode="point_to_point",
        )

        # 2. Main Temple Courtyard Terrace Width (North to South edge)
        terrace_n = _closest_vertex_colmap([76.0, 8.9, 804.8])
        terrace_s = _closest_vertex_colmap([76.0, -8.9, 804.8])
        terrace_res = self.measure_points(
            [self.colmap_to_threejs(terrace_s), self.colmap_to_threejs(terrace_n)],
            mode="point_to_point",
        )

        # 3. Trifoliate Portico Pilaster-to-Pilaster Outer Width
        pil_left = _closest_vertex_colmap([72.0, -2.5, 811.5])
        pil_right = _closest_vertex_colmap([72.0, 2.5, 811.5])
        portico_w_res = self.measure_points(
            [self.colmap_to_threejs(pil_left), self.colmap_to_threejs(pil_right)],
            mode="point_to_point",
        )

        # 4. Portico Entrance Arch / Lintel Height (Threshold to Upper Lintel Beam)
        lintel_bot = _closest_vertex_colmap([72.5, 0.0, 807.2])
        lintel_top = _closest_vertex_colmap([72.5, 0.0, 814.3])
        portico_h_res = self.measure_points(
            [self.colmap_to_threejs(lintel_bot), self.colmap_to_threejs(lintel_top)],
            mode="point_to_point",
        )

        # 5. West Shrine (Temple 2) Tower Height (Plinth Terrace -> Crown)
        d_west = np.hypot(vc[:, 0] - (-15.2), vc[:, 1] - 2.2)
        west_tower = vc[d_west < 4.5]
        west_apex_col = west_tower[int(np.argmax(west_tower[:, 2]))]
        west_base_col = _closest_vertex_colmap([-15.2, 2.2, 815.5])
        west_h_res = self.measure_points(
            [self.colmap_to_threejs(west_base_col), self.colmap_to_threejs(west_apex_col)],
            mode="point_to_point",
        )

        # 6. Inter-Monument Connecting Causeway Length (Main Terrace West Edge -> West Shrine Terrace East Edge)
        causeway_east = _closest_vertex_colmap([63.0, -1.0, 804.6])
        causeway_west = _closest_vertex_colmap([-6.0, 0.0, 814.0])
        causeway_res = self.measure_points(
            [self.colmap_to_threejs(causeway_east), self.colmap_to_threejs(causeway_west)],
            mode="point_to_point",
        )

        benchmarks = [
            {
                "id": "BM-01",
                "label": "Main Temple Height (Plinth to Shikhara Apex)",
                "temple": "Main Temple (Temple 1)",
                "result": height_res.to_dict(),
                "camera_view": {"pos": [40.0, -15.0, 22.0], "target": [46.2, -1.5, 18.5]},
            },
            {
                "id": "BM-02",
                "label": "Courtyard Terrace Width (South to North)",
                "temple": "Main Temple (Temple 1)",
                "result": terrace_res.to_dict(),
                "camera_view": {"pos": [30.0, -12.0, 26.0], "target": [46.5, -1.5, 11.5]},
            },
            {
                "id": "BM-03",
                "label": "Trifoliate Portico Facade Span",
                "temple": "Main Temple (Temple 1)",
                "result": portico_w_res.to_dict(),
                "camera_view": {"pos": [35.5, -2.0, 17.5], "target": [42.6, -2.0, 16.5]},
            },
            {
                "id": "BM-04",
                "label": "Portico Sanctum Height (Threshold to Lintel)",
                "temple": "Main Temple (Temple 1)",
                "result": portico_h_res.to_dict(),
                "camera_view": {"pos": [35.5, -2.2, 16.0], "target": [43.2, -2.0, 15.5]},
            },
            {
                "id": "BM-05",
                "label": "West Shrine Height (Plinth to Crown)",
                "temple": "West Shrine (Temple 2)",
                "result": west_h_res.to_dict(),
                "camera_view": {"pos": [-33.0, -12.0, 26.0], "target": [-44.5, 0.2, 23.0]},
            },
            {
                "id": "BM-06",
                "label": "Processional Causeway Span (East to West)",
                "temple": "Complex Site",
                "result": causeway_res.to_dict(),
                "camera_view": {"pos": [0.0, -45.0, 40.0], "target": [0.0, -1.5, 14.0]},
            },
        ]

        return {
            "site": "Amb Hindu Shahi Temple Complex",
            "calibration": asdict(self.calibration),
            "benchmarks": benchmarks,
        }
