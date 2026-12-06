# -*- coding: utf-8 -*-
"""抓取候选解码：从标注或质量图得到 top-k 抓取，并做去重。

Jacquard 标注有个特点：同一位置会连续出现多行，第一行是默认夹爪尺寸（2cm），
后面是同一抓取的不同开口尺寸。解码时必须按位置去重，否则候选会被同一点刷满。
"""
from __future__ import annotations

import math

from src.data.jacquard import Grasp


def _angle_diff(a: float, b: float) -> float:
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def dedup_by_position(grasps: list[Grasp], tol_px: float = 3.0) -> list[Grasp]:
    """同一位置的重复标注只保留第一条（即默认夹爪尺寸那条）。"""
    kept: list[Grasp] = []
    for g in grasps:
        for k in kept:
            if math.hypot(g.x - k.x, g.y - k.y) <= tol_px and _angle_diff(g.theta, k.theta) <= 3.0:
                break
        else:
            kept.append(g)
    return kept


def nms(cands: list[dict], dist_px: float, angle_tol_deg: float) -> list[dict]:
    """按分数从高到低贪心抑制：中心太近或角度太接近的候选视为重复。"""
    kept: list[dict] = []
    for c in sorted(cands, key=lambda x: -x["score"]):
        ok = True
        for k in kept:
            d = math.hypot(c["x"] - k["x"], c["y"] - k["y"])
            if d <= dist_px and _angle_diff(c["theta"], k["theta"]) <= angle_tol_deg:
                ok = False
                break
        if ok:
            kept.append(c)
    return kept


def from_annotation(grasps: list[Grasp], cfg: dict) -> list[dict]:
    """用标注当检测结果（链路验证用，不是真实推理）。"""
    gcfg = cfg.get("grasp", {}) or {}
    topk = int(gcfg.get("topk", 5))
    min_w = float(gcfg.get("min_grasp_width_px", 20))
    max_w = float(gcfg.get("max_grasp_width_px", 300))
    dist = float(gcfg.get("nms_distance_px", 40))
    ang = float(gcfg.get("angle_tolerance_deg", 30))

    uniq = dedup_by_position(grasps)
    cands = []
    for i, g in enumerate(uniq):
        if not (min_w <= g.opening <= max_w):
            continue
        cands.append({
            "x": float(g.x),
            "y": float(g.y),
            "theta": float(g.theta),
            "width": float(g.opening),
            "height": float(g.jaws),
            "score": 1.0,          # 标注没有置信度，链路验证阶段统一置 1
            "source": "annotation",
        })
    return nms(cands, dist, ang)[:topk]


def from_quality_map(quality, sin2, cos2, width, cfg: dict) -> list[dict]:
    """从模型输出的质量图取局部极大值，解码成抓取候选。

    quality / sin2 / cos2 / width 都是同尺寸二维数组（numpy）。
    用 numpy 向量化找峰值：300×300 上纯 Python 双循环要 ~190ms，
    向量化后降到个位数毫秒，是整条链路里最值得优化的一步。
    """
    import numpy as np

    gcfg = cfg.get("grasp", {}) or {}
    topk = int(gcfg.get("topk", 5))
    thr = float(gcfg.get("score_threshold", 0.3))
    min_w = float(gcfg.get("min_grasp_width_px", 20))
    max_w = float(gcfg.get("max_grasp_width_px", 300))
    dist = float(gcfg.get("nms_distance_px", 40))
    ang = float(gcfg.get("angle_tolerance_deg", 30))

    h, w = quality.shape
    pad = np.pad(quality, 1, mode="constant", constant_values=-np.inf)
    neigh_max = np.maximum.reduce(
        [pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    peak_mask = (quality >= neigh_max) & (quality >= thr) & (width >= min_w) & (width <= max_w)

    ys, xs = np.nonzero(peak_mask)
    if len(xs) == 0:
        return []
    thetas = np.degrees(np.arctan2(sin2[ys, xs], cos2[ys, xs]) / 2.0)
    widths = width[ys, xs]
    scores = quality[ys, xs]

    # 只对分数最高的若干峰做 NMS，避免平台区产生的上千个候选拖慢排序
    order = np.argsort(-scores)[:200]
    cands = [{
        "x": float(xs[i]), "y": float(ys[i]),
        "theta": float(thetas[i]),
        "width": float(widths[i]),
        "height": float(widths[i]) * 0.3,
        "score": float(scores[i]),
        "source": "model",
    } for i in order]
    return nms(cands, dist, ang)[:topk]
