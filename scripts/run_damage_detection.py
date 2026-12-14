#!/usr/bin/env python3
"""
CLI Runner for Virsa3D AI Damage Detection Module.
Runs YOLOE-11s-seg + 3D Geometric Anomaly Fusion across calibrated drone views
and exports red 3D damage overlay meshes + inspection.json for GitHub Pages and FastAPI.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.damage_detection.pipeline import TempleDamagePipeline


def main():
    parser = argparse.ArgumentParser(description="Virsa3D AI Heritage Damage Detection")
    parser.add_argument("--max-views", type=int, default=28, help="Number of diverse calibrated drone views to analyze")
    parser.add_argument("--max-regions", type=int, default=24, help="Maximum clustered 3D damaged regions to export")
    parser.add_argument("--conf", type=float, default=0.07, help="YOLO confidence threshold")
    parser.add_argument("--weights", type=str, default=None, help="Optional path to custom trained YOLO .pt weights")
    args = parser.parse_args()

    print("=" * 75)
    print("VIRSA3D: AI HERITAGE DAMAGE DETECTION (YOLOE + 3D GEOMETRIC FUSION)")
    print("=" * 75)

    pipeline = TempleDamagePipeline(
        repo_root=str(REPO_ROOT),
        weights_path=args.weights,
        conf_threshold=args.conf,
    )
    payload = pipeline.run(max_views=args.max_views, max_regions=args.max_regions)

    print("\n" + "=" * 75)
    print(f"Health Score: {payload['health_score']}/100 | Anomalies Detected: {payload['total_anomalies_logged']}")
    for d in payload["defects"]:
        print(
            f"  [{d['id']}] ({d['severity']:8s} | {d['severity_score']:2d}/100 | conf={d['confidence']:.2f}) "
            f"{d['category']} @ {d['location_description']} | {d['surface_area_m2']} m2"
        )
    print("=" * 75)


if __name__ == "__main__":
    main()
