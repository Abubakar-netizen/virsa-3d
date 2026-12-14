import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.generic_pipeline.reconstructor import GenericVirsa3DPipeline


class TestGenericPipeline(unittest.TestCase):
    def test_minimum_images_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "ds"
            out = Path(tmp) / "out"
            ds.mkdir()
            for i in range(2):
                img = np.zeros((120, 120, 3), dtype=np.uint8)
                cv2.imwrite(str(ds / f"v{i}.jpg"), img)

            pipeline = GenericVirsa3DPipeline()
            with self.assertRaises(ValueError):
                pipeline.run(ds, out, title="Too Few")

    def test_end_to_end_synthetic_dataset_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "ds"
            out = Path(tmp) / "out"
            ds.mkdir()

            # Build 4 textured synthetic architectural views
            for i in range(4):
                img = np.full((240, 240, 3), 120, dtype=np.uint8)
                cv2.rectangle(img, (40 + i * 4, 30), (190 + i * 4, 210), (185, 165, 130), -1)
                cv2.line(img, (90 + i * 4, 60), (95 + i * 4, 190), (45, 35, 30), 3)
                cv2.imwrite(str(ds / f"view_{i}.jpg"), img)

            events = []
            pipeline = GenericVirsa3DPipeline(
                max_images=4,
                working_max_dim=320,
                target_dense_points=2500,
                target_mesh_faces=4000,
                progress_callback=events.append,
            )
            report = pipeline.run(ds, out, title="Synthetic Gate")

            self.assertTrue((out / "model.glb").exists())
            self.assertTrue((out / "damage_overlay.glb").exists())
            self.assertTrue((out / "pointcloud.ply").exists())
            self.assertTrue((out / "report.json").exists())
            self.assertTrue((out / "inspection.json").exists())
            self.assertGreater(report["mesh_faces"], 0)
            self.assertIn("width_m", report["dimensions"])
            self.assertTrue(any(e["stage"] == "damage_metrology" and e["progress_pct"] == 100 for e in events))


if __name__ == "__main__":
    unittest.main()
