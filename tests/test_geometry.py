# -*- coding: utf-8 -*-
"""几何与解码逻辑单测（只用标准库 + numpy，无需 GPU）。"""
from __future__ import annotations

import unittest

import numpy as np

from src.data.jacquard import Grasp
from src.geometry.calibration import camera_to_base, pixel_to_camera, rotation_z
from src.infer.grasps import dedup_by_position, nms

CAM = {"fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0, "depth_scale": 1.0}
IDENT = {"base_from_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}


class TestProjection(unittest.TestCase):
    def test_center_pixel_maps_to_optical_axis(self):
        p = pixel_to_camera(50, 50, 2.0, CAM)
        np.testing.assert_allclose(p, [0.0, 0.0, 2.0])

    def test_offset_pixel(self):
        # 右移 10 像素、深度 2 米、fx=100 -> x = 10*2/100 = 0.2
        p = pixel_to_camera(60, 50, 2.0, CAM)
        np.testing.assert_allclose(p, [0.2, 0.0, 2.0])

    def test_depth_scale(self):
        cam = dict(CAM, depth_scale=0.001)          # 毫米 -> 米
        p = pixel_to_camera(50, 50, 2000.0, cam)
        np.testing.assert_allclose(p, [0.0, 0.0, 2.0])

    def test_invalid_depth_raises(self):
        with self.assertRaises(ValueError):
            pixel_to_camera(50, 50, 0.0, CAM)

    def test_identity_extrinsics(self):
        p = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(camera_to_base(p, IDENT), p)

    def test_translation_extrinsics(self):
        ext = {"base_from_camera": [[1, 0, 0, 0.5], [0, 1, 0, -0.2], [0, 0, 1, 1.0], [0, 0, 0, 1]]}
        out = camera_to_base(np.array([0.0, 0.0, 0.0]), ext)
        np.testing.assert_allclose(out, [0.5, -0.2, 1.0])

    def test_bad_extrinsics_shape(self):
        with self.assertRaises(ValueError):
            camera_to_base(np.zeros(3), {"base_from_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})

    def test_rotation_z_90(self):
        R = rotation_z(90.0)
        np.testing.assert_allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


class TestDecode(unittest.TestCase):
    def test_dedup_same_position(self):
        gs = [
            Grasp(10, 10, 30, 100, 30),
            Grasp(10, 10, 30, 80, 25),     # 同位置不同开口，应被去掉
            Grasp(50, 50, 0, 100, 30),
        ]
        out = dedup_by_position(gs)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].opening, 100)

    def test_dedup_keeps_different_angle(self):
        gs = [Grasp(10, 10, 0, 100, 30), Grasp(10, 10, 60, 100, 30)]
        out = dedup_by_position(gs)
        self.assertEqual(len(out), 2)

    def test_nms_suppresses_close(self):
        cands = [
            {"x": 10, "y": 10, "theta": 20, "score": 0.9},
            {"x": 15, "y": 10, "theta": 20, "score": 0.8},   # 太近，抑制
            {"x": 200, "y": 200, "theta": 20, "score": 0.7},
        ]
        out = nms(cands, dist_px=40, angle_tol_deg=30)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["score"], 0.9)

    def test_nms_keeps_far_same_angle(self):
        cands = [
            {"x": 10, "y": 10, "theta": 20, "score": 0.9},
            {"x": 100, "y": 10, "theta": 20, "score": 0.8},
        ]
        out = nms(cands, dist_px=40, angle_tol_deg=30)
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
