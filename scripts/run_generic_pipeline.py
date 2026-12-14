"""
CLI entry point for the standalone Virsa 3D Generic Dataset-to-3D Pipeline.
Emits JSON progress events line-by-line to stdout for live UI / server tracking.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generic_pipeline.reconstructor import GenericVirsa3DPipeline


def emit_event(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Virsa3D Generic 5-Stage 3D Pipeline on a multi-view dataset")
    parser.add_argument("--dataset-dir", required=True, help="Directory containing input dataset images")
    parser.add_argument("--output-dir", required=True, help="Output directory for model.glb, overlay, report.json")
    parser.add_argument("--title", default="Custom 3D Model", help="Human-readable project title")
    parser.add_argument("--max-images", type=int, default=80, help="Max views to process")
    args = parser.parse_args()

    try:
        pipeline = GenericVirsa3DPipeline(
            max_images=args.max_images,
            progress_callback=emit_event,
        )
        report = pipeline.run(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            title=args.title,
        )
        emit_event({"type": "complete", "report": report})
        return 0
    except Exception as exc:
        emit_event({"type": "error", "message": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
