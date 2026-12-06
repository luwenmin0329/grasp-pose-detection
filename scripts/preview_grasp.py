#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可视化验证：把 GT 抓取矩形、质量图、角度图并排画出来。

用法（项目根目录）：
  python scripts/preview_grasp.py                    # 取第一个场景
  python scripts/preview_grasp.py --index 3          # 取第 4 个场景
输出：outputs/preview_grasp.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import (  # noqa: E402
    grasps_to_maps, list_scenes, parse_grasps, read_depth, rect_corners,
)


def _tile(img, size=512):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _label(img, text):
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default="outputs/preview_grasp.png")
    args = ap.parse_args()

    scenes = list_scenes(args.root)
    if not scenes:
        print("[fail] 没找到 *_grasps.txt，检查 %s 下的解压结构" % args.root)
        return 2
    print("场景总数: %d" % len(scenes))
    s = scenes[min(args.index, len(scenes) - 1)]
    print("当前场景: %s" % s["id"])
    print("  rgb  : %s" % s["rgb"])
    print("  depth: %s" % s["depth"])
    print("  grasps: %s" % s["grasps"])

    if not s["rgb"]:
        print("[fail] 找不到对应 RGB 图")
        return 3

    bgr = cv2.imread(str(s["rgb"], ), cv2.IMREAD_COLOR)
    if bgr is None:
        print("[fail] 读不到 RGB: %s" % s["rgb"])
        return 4
    h, w = bgr.shape[:2]
    print("图像尺寸: %dx%d" % (w, h))

    grasps = parse_grasps(s["grasps"])
    print("抓取标注数量: %d" % len(grasps))
    for g in grasps[:5]:
        print("  x=%.1f y=%.1f theta=%.1f opening=%.1f jaws=%.1f"
              % (g.x, g.y, g.theta, g.opening, g.jaws))

    maps = grasps_to_maps(grasps, h, w)
    print("质量图非零像素: %d (%.1f%%)"
          % (int((maps["quality"] > 0).sum()), 100.0 * float((maps["quality"] > 0).mean())))

    # 1) RGB + GT 矩形
    vis_rect = bgr.copy()
    for g in grasps:
        pts = rect_corners(g.x, g.y, g.theta, g.opening, g.jaws).astype(np.int32)
        cv2.polylines(vis_rect, [pts], True, (0, 255, 0), 2)
        long_axis = pts[0] - pts[3]
        cv2.arrowedLine(vis_rect, tuple(pts[3]), tuple(pts[0]), (0, 200, 255), 2, tipLength=0.15)

    # 2) 深度图
    depth = read_depth(s["depth"]) if s["depth"] else None
    if depth is None or depth.size == 0:
        vis_depth = np.zeros((h, w, 3), np.uint8)
            # 无深度时留黑
    else:
        d = depth.astype(np.float32)
        d[d <= 0] = np.nan
        if np.all(np.isnan(d)):
            vis_depth = np.zeros((h, w, 3), np.uint8)
        else:
            lo, hi = np.nanpercentile(d, [2, 98])
            d = (d - lo) / max(hi - lo, 1e-6)
            d = np.clip(np.nan_to_num(d, nan=0.0), 0, 1)
            vis_depth = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    # 3) 质量图
    vis_quality = cv2.applyColorMap((maps["quality"] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)

    # 4) 角度图（sin2θ / cos2θ -> 角度 -> 灰度）
    theta2 = np.arctan2(maps["sin2"], maps["cos2"])
    covered = maps["quality"] > 0
    ang_norm = np.zeros((h, w), np.float32)
    ang_norm[covered] = (theta2[covered] / (2 * np.pi) + 0.5) % 1.0
    vis_angle = cv2.applyColorMap((ang_norm * 255).astype(np.uint8), cv2.COLORMAP_HSV)

    grid = np.vstack([
        np.hstack([_label(_tile(vis_rect), "RGB + GT grasps"), _label(_tile(vis_depth), "Depth")]),
        np.hstack([_label(_tile(vis_quality), "Quality map"), _label(_tile(vis_angle), "Angle 2theta")]),
    ])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print("[done] %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
