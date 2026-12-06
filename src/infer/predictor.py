# -*- coding: utf-8 -*-
"""推理后端：把深度图变成抓取候选。

两种来源：
  AnnotationDetector —— 用标注当检测结果，只验证链路（不能报准确率）
  OnnxDetector       —— 真正跑 GG-CNN（ONNX Runtime，CPU）
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.infer.grasps import from_annotation, from_quality_map

MAX_WIDTH_PX = 150.0    # 与 build_dataset.py 的归一化基准保持一致


class AnnotationDetector:
    name = "annotation"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def detect(self, depth: np.ndarray | None, grasps) -> list[dict]:
        return from_annotation(grasps, self.cfg)


class OnnxDetector:
    name = "onnx"

    def __init__(self, cfg: dict, onnx_path: str | None = None):
        import onnxruntime as ort
        icfg = cfg.get("inference", {}) or {}
        path = onnx_path or icfg.get("onnx_path", "outputs/model/ggcnn.onnx")
        if not Path(path).exists():
            raise FileNotFoundError("ONNX 模型不存在: %s（先跑 export_onnx.py）" % path)
        self.size = int(icfg.get("input_size", 300))
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.cfg = cfg

    def _preprocess(self, depth: np.ndarray) -> np.ndarray:
        d = depth.astype(np.float32).copy()
        bad = ~np.isfinite(d) | (d <= 0)
        if bad.any():
            d[bad] = np.nanmedian(d[~bad]) if (~bad).any() else 0.0
        d = cv2.resize(d, (self.size, self.size), interpolation=cv2.INTER_AREA)
        std = float(d.std())
        d = (d - float(d.mean())) / (std if std > 1e-6 else 1.0)
        return d[None, None, :, :].astype(np.float32)

    def detect(self, depth: np.ndarray | None, grasps) -> list[dict]:
        if depth is None:
            return []
        x = self._preprocess(depth)
        out = self.sess.run(None, {self.input_name: x})[0][0]
        quality, sin2, cos2 = out[0], out[1], out[2]
        width_px = out[3] * MAX_WIDTH_PX

        # 输出在 300 尺度，候选坐标要映射回原图尺寸
        cands = from_quality_map(quality, sin2, cos2, width_px, self.cfg)
        h, w = depth.shape[:2]
        sx, sy = w / float(self.size), h / float(self.size)
        for c in cands:
            c["x"] *= sx
            c["y"] *= sy
            c["width"] *= (sx + sy) / 2.0
            c["height"] *= (sx + sy) / 2.0
        return cands


def build_detector(cfg: dict):
    backend = str((cfg.get("inference", {}) or {}).get("backend", "gt")).lower()
    if backend in ("gt", "annotation"):
        return AnnotationDetector(cfg)
    if backend == "onnx":
        return OnnxDetector(cfg)
    raise ValueError("未知 inference.backend: %s" % backend)
