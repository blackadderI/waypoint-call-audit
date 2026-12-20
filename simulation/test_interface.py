"""Checks on recorded images, synthetic depth and observation routing."""

import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from geometry import locate, proposals
from prompt import compose

CAL = dict(f=128.0, cam=[0.0, 0.0, 1.0], R=np.eye(3).tolist(), far=8.0)
DATA = Path(__file__).resolve().parents[1] / "data"


class TestInterface(unittest.TestCase):
    def test_rgb(self):
        for task in (2, 6, 8):
            rgb = cv2.cvtColor(
                cv2.imread(str(DATA / f"scene{task}.png")), cv2.COLOR_BGR2RGB
            )
            self.assertEqual(rgb.shape, (256, 256, 3))
            pts = proposals(rgb)
            self.assertTrue(0 < len(pts) <= 14)
            _, rows = locate(rgb, CAL, None)
            self.assertTrue(all(len(row) == 3 for row in rows))
            self.assertEqual([(r[1], r[2]) for r in rows], pts)

    def test_depth_and_missing_values(self):
        rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        with patch("geometry.proposals", return_value=[(128, 128)]):
            depth = np.full((256, 256), 0.5)

            def get_row():
                return locate(rgb, CAL, depth)[1][0]

            self.assertEqual(get_row()[3:], [0.5, -0.002, -0.002, 0.5, "high"])
            depth[127, 127] = 0.52
            self.assertEqual(get_row()[-1], "medium")
            depth[127, 127] = 0.54
            self.assertEqual(get_row()[-1], "missing")
            depth[127, 127:129] = np.nan
            self.assertEqual(get_row()[-1], "high")
            depth[127, 129] = np.nan
            self.assertEqual(get_row()[-1], "missing")

    def test_prompt(self):
        frame = base64.b64encode((DATA / "scene2.png").read_bytes()).decode()
        for a in "BCDEGH":
            depth = a in "CEGH"
            row = ["A", 37, 42] + ([0.55, 0.3, 0.25, 0.9, "high"] if depth else [])
            d = dict(
                i=1,
                prompt="Trial.",
                frames=[frame, frame],
                init={"sha": "hidden-hash"},
                geom=dict(cal=CAL, marked=frame, rows=[row]),
                goal="place bowl",
                history=[],
            )
            with TemporaryDirectory() as td:
                content, cap = compose(d, a, Path(td))
            text = content[-1]["text"]
            self.assertNotIn("hidden-hash", text)
            self.assertEqual("world_x_m" in text, depth)
            self.assertEqual(cap, 1 if a in "BC" else 3)
            self.assertEqual("one to three ordered targets" in text, a in "DEGH")


if __name__ == "__main__":
    unittest.main()
