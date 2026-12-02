"""Unit tests for RiftWeaver state machine, parallax worldgen, and VFX composer."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rift_logic import Detection, RiftStateMachine, _wrap_angle  # noqa: E402


class TestRiftStateMachine(unittest.TestCase):
    def test_hysteresis_ignores_brief_triggers_and_dropouts(self) -> None:
        sm = RiftStateMachine(frame_w=640, frame_h=480, n_open=4, n_close=4, m_lost=6)
        tear = [
            Detection(1, 0.9, 120, 180, 200, 260),
            Detection(1, 0.9, 440, 180, 520, 260),
        ]

        # 2 frames of tear_open should NOT trigger RIFT_ACTIVE (requires n_open=4)
        for _ in range(2):
            st = sm.update(tear)
            self.assertEqual(st.mode, "IDLE")

        # 1 empty frame resets run; then 4 consecutive tear frames activate RIFT_ACTIVE
        sm.update([])
        for i in range(4):
            st = sm.update(tear)
        self.assertEqual(st.mode, "RIFT_ACTIVE")
        self.assertGreater(st.open_progress, 0.0)

        # Brief 3-frame dropout (< m_lost=6) must stay RIFT_ACTIVE
        for _ in range(3):
            st = sm.update([])
            self.assertEqual(st.mode, "RIFT_ACTIVE")

        # Brief 2-frame seal_fist (< n_close=4) must stay RIFT_ACTIVE
        fist = [Detection(2, 0.9, 280, 200, 360, 280)]
        for _ in range(2):
            st = sm.update(fist)
            self.assertEqual(st.mode, "RIFT_ACTIVE")

    def test_full_lifecycle_transitions(self) -> None:
        sm = RiftStateMachine(frame_w=640, frame_h=480, n_open=3, n_close=3, m_lost=5)
        pinch = [
            Detection(0, 0.9, 150, 200, 210, 260),
            Detection(0, 0.9, 430, 200, 490, 260),
        ]
        tear = [
            Detection(1, 0.9, 120, 180, 200, 260),
            Detection(1, 0.9, 440, 180, 520, 260),
        ]
        fist = [Detection(2, 0.9, 280, 200, 360, 280)]

        # IDLE -> ANCHORING
        for _ in range(2):
            st = sm.update(pinch)
        self.assertEqual(st.mode, "ANCHORING")
        self.assertEqual(len(st.anchor_pts), 2)

        # ANCHORING -> RIFT_ACTIVE
        for _ in range(3):
            st = sm.update(tear)
        self.assertEqual(st.mode, "RIFT_ACTIVE")
        for _ in range(7):
            st = sm.update(tear)
        self.assertAlmostEqual(st.open_progress, 1.0, places=3)
        self.assertGreater(st.rift_area_pct, 5.0)

        # RIFT_ACTIVE -> SEALING -> IDLE
        for _ in range(3):
            st = sm.update(fist)
        self.assertEqual(st.mode, "SEALING")
        for _ in range(10):
            st = sm.update(fist)
        self.assertEqual(st.mode, "IDLE")
        self.assertAlmostEqual(st.open_progress, 0.0, places=5)

    def test_two_hand_angle_and_wraparound_smoothing(self) -> None:
        sm = RiftStateMachine(frame_w=640, frame_h=480, n_open=1, ema_alpha=0.5)
        # Hands tilted ~45 deg (+pi/4)
        tear_pos = [
            Detection(1, 0.9, 180, 130, 220, 170),  # (200, 150)
            Detection(1, 0.9, 380, 330, 420, 370),  # (400, 350)
        ]
        st = sm.update(tear_pos)
        self.assertAlmostEqual(st.angle_rad, math.pi / 4.0, places=3)

        # Verify wrap-around helper handles +/-pi boundary smoothly
        self.assertAlmostEqual(_wrap_angle(math.pi + 0.2), -math.pi + 0.2, places=6)
        sm.angle_rad = math.pi - 0.05
        sm._smooth_geometry(320.0, 240.0, 250.0, 120.0, -math.pi + 0.05)
        # Shortest step from (pi - 0.05) toward (-pi + 0.05) crosses pi smoothly, staying near +-pi
        self.assertGreater(abs(sm.angle_rad), 3.0)


class TestWorldAndVFX(unittest.TestCase):
    def test_world_and_vfx_render_valid_frames(self) -> None:
        try:
            import numpy as np
            from rift_vfx import RiftVFXRenderer
            from world_gen import OtherworldRenderer
        except ImportError as exc:
            self.skipTest(f"Optional CV dependencies unavailable: {exc}")

        w, h = 320, 180
        base = np.full((h, w, 3), 30, dtype=np.uint8)
        sm = RiftStateMachine(w, h, n_open=1)
        tear = [
            Detection(1, 0.95, 40, 60, 90, 120),
            Detection(1, 0.95, 230, 60, 280, 120),
        ]
        for _ in range(8):
            st = sm.update(tear)

        vfx = RiftVFXRenderer()
        for world_name in ("celestial", "nebula"):
            world = OtherworldRenderer(world=world_name)
            world_frame = world.render(t=1.2, offset_x=0.25, offset_y=-0.1, w=w, h=h)
            self.assertEqual(world_frame.shape, (h, w, 3))
            self.assertEqual(world_frame.dtype, np.uint8)

            out = vfx.render(base, st, world, t=1.2, fps=30.0, conf_thresh=0.45, show_debug=True)
            self.assertEqual(out.shape, (h, w, 3))
            self.assertEqual(out.dtype, np.uint8)
            diff = int(np.abs(out.astype(np.int16) - base.astype(np.int16)).sum())
            self.assertGreater(diff, 10000)


class TestEvalUtils(unittest.TestCase):
    def test_iou_matching_and_confusion_notes(self) -> None:
        try:
            from eval_utils import BoxEval, match_predictions, safe_prf
        except ImportError as exc:
            self.skipTest(f"Optional CV dependencies unavailable: {exc}")

        gt = [
            BoxEval(cls_id=1, x1=100, y1=100, x2=200, y2=200),
            BoxEval(cls_id=2, x1=300, y1=100, x2=400, y2=200),
        ]
        preds = [
            BoxEval(cls_id=1, x1=105, y1=102, x2=198, y2=198, conf=0.92),  # TP
            BoxEval(cls_id=0, x1=302, y1=102, x2=398, y2=198, conf=0.81),  # Class confusion with GT cls=2
            BoxEval(cls_id=1, x1=10, y1=10, x2=50, y2=50, conf=0.60),       # Pure FP
        ]
        tp, fp, fn, n_fp, n_fn, notes = match_predictions(gt, preds, iou_thresh=0.50)
        self.assertEqual(tp[1], 1)
        self.assertEqual(fp[0], 1)
        self.assertEqual(fp[1], 1)
        self.assertEqual(fn[2], 1)
        self.assertEqual(n_fp, 2)
        self.assertEqual(n_fn, 1)
        self.assertTrue(any("Confusion:" in n for n in notes))
        self.assertTrue(any("FP:" in n for n in notes))

        p, r, f1 = safe_prf(sum(tp.values()), n_fp, n_fn)
        self.assertAlmostEqual(p, 1.0 / 3.0, places=4)
        self.assertAlmostEqual(r, 0.5, places=4)
        self.assertGreater(f1, 0.0)


class TestPrepareSplit(unittest.TestCase):
    def test_source_split_rejects_overlap_and_creates_dataset(self) -> None:
        try:
            import cv2
            import numpy as np
            import prepare_split
        except ImportError as exc:
            self.skipTest(f"Optional CV dependencies unavailable: {exc}")

        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "data_raw"
            out_dir = tmp_path / "dataset"
            for sess in ("s1", "s2", "s3"):
                s_dir = raw_dir / sess
                s_dir.mkdir(parents=True)
                img = np.zeros((120, 160, 3), dtype=np.uint8)
                cv2.imwrite(str(s_dir / f"{sess}_0000.jpg"), img)
                (s_dir / f"{sess}_0000.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

            # Overlapping session must fail
            with patch.object(sys, "argv", [
                "prepare_split.py", "--raw", str(raw_dir), "--out", str(out_dir),
                "--train", "s1", "--val", "s1", "--test", "s3",
            ]):
                self.assertEqual(prepare_split.main(), 1)

            # Disjoint sessions must succeed
            summary_path = tmp_path / "docs" / "dataset-summary.txt"
            with patch.object(prepare_split, "ROOT", tmp_path), \
                 patch.object(prepare_split, "DATASET_SUMMARY_PATH", summary_path), \
                 patch.object(sys, "argv", [
                     "prepare_split.py", "--raw", str(raw_dir), "--out", str(out_dir),
                     "--train", "s1", "--val", "s2", "--test", "s3",
                 ]):
                self.assertEqual(prepare_split.main(), 0)

            self.assertTrue((out_dir / "data.yaml").exists())
            self.assertTrue((out_dir / "images" / "train" / "s1__s1_0000.jpg").exists())
            self.assertTrue((out_dir / "labels" / "test" / "s3__s3_0000.txt").exists())
            self.assertTrue((tmp_path / "runs" / "label-check" / "test_grid.jpg").exists())
            self.assertTrue(summary_path.exists())


if __name__ == "__main__":
    unittest.main()
