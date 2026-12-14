#!/usr/bin/env python3
"""
CLI Runner for Virsa3D AI Architectural Measurement & Scale Verification.
Runs YOLOE-11s-seg structural component segmentation across calibrated drone views,
projects masks onto the 3D temple mesh, and cross-verifies real metric dimensions
against WGS84 EXIF GPS baselines and calibrated DJI FC8482 camera geometry.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.measurement.ai_measurer import AIArchitecturalMeasurer


def main():
    parser = argparse.ArgumentParser(description="Virsa3D AI Architectural Component Metrology")
    parser.add_argument("--max-views", type=int, default=10, help="Number of calibrated drone views for AI component segmentation")
    parser.add_argument("--conf", type=float, default=0.09, help="YOLOE confidence threshold")
    args = parser.parse_args()

    print("=" * 78)
    print("VIRSA3D: AI ARCHITECTURAL MEASUREMENT & GPS/PHOTOGRAMMETRIC VERIFICATION")
    print("=" * 78)

    measurer = AIArchitecturalMeasurer(repo_root=str(REPO_ROOT), conf_threshold=args.conf)
    payload = measurer.run(max_views=args.max_views)

    gps = payload["gps_scale_verification"]
    print("\n[Geodetic GPS Scale Verification]")
    print(
        f"  Matched Cameras: {gps.get('matched_cameras')} | Baseline Pairs (>25m): {gps.get('baseline_pairs_tested')} "
        f"| Median Scale Ratio: {gps.get('median_scale_ratio')} (std={gps.get('scale_std')})"
    )
    print(f"  GPS Span: {gps.get('gps_span_m')} m | 3D Model Camera Span: {gps.get('model_camera_span_m')} m")

    print("\n[AI-Measured Architectural Components]")
    for comp in payload["ai_components"]:
        r = comp["result"]
        pv = comp["photogrammetric_verification"]
        print(
            f"  [{comp['id']}] {comp['name']} (conf={comp['confidence']:.2f}, views={comp['supporting_views']}): "
            f"3D={r['total_length_3d_m']:.3f}m | dXY={r['horizontal_span_m']:.3f}m | dZ={r['vertical_delta_m']:.3f}m "
            f"| Verified by {pv['confirming_cameras_total']} cameras"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
