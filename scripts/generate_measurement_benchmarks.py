#!/usr/bin/env python3
"""
CLI Generator for Virsa3D Architectural Measurement Benchmarks.
Computes calibrated 1:1 SI metric reference dimensions directly from the
reconstructed 3D mesh and exports benchmarks.json for GitHub Pages and FastAPI.
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.measurement.metrology import MetrologyEngine


def main():
    mesh_path = REPO_ROOT / "docs" / "static" / "amb_temple_web.glb"
    engine = MetrologyEngine(mesh_path=str(mesh_path))
    data = engine.generate_architectural_benchmarks()

    for rel in ["docs/api/measurement/benchmarks.json", "src/web/api/measurement/benchmarks.json"]:
        out = REPO_ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[Measurement] Exported -> {rel}")

    print("\nVerified Architectural Dimensions:")
    for bm in data["benchmarks"]:
        r = bm["result"]
        print(
            f"  [{bm['id']}] {bm['label']}: "
            f"3D={r['total_length_3d_m']:.3f} m | dXY={r['horizontal_span_m']:.3f} m | dZ={r['vertical_delta_m']:.3f} m "
            f"(±{r['uncertainty_cm']:.2f} cm)"
        )


if __name__ == "__main__":
    main()
