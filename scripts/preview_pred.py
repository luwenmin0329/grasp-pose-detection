#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可视化：GG-CNN 预测 vs 数据集标注。

每张图上，蓝框是数据集给的真值抓取（只画前几条，避免糊成一片），
绿框是模型预测的前 3 个候选。对比看位置是否落在物体上、角度是否对齐。

用法：
  python scripts/preview_pred.py --scenes 3 --out outputs/preview_pred.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import list_scenes, parse_grasps, read_depth   # noqa: E402
from src.infer.predictor import build_detector                        # noqa: E402


def draw(img, x, y, w, h, theta, color, thick=2):
    box = cv2.boxPoints(((float(x), float(y)), (float(w), float(h)), float(theta)))
    cv2.drawContours(img, [np.intp(box)], 0, color, thick)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--scenes", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="outputs/preview_pred.png")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    detector = build_detector(cfg)

    scenes = list_scenes(args.root)[args.start:args.start + args.scenes]
    if not scenes:
        print("[fail] 没有可用场景")
        return 2

    tiles = []
    for s in scenes:
        img = cv2.imread(s["rgb"]) if s.get("rgb") else None
        if img is None:
            print("[warn] 读不到 RGB: %s" % s["id"])
            continue
        depth = read_depth(s["depth"]) if s["depth"] else None
        cands = detector.detect(depth, parse_grasps(s["grasps"]))

        for g in parse_grasps(s["grasps"])[:8]:        # 真值只画前 8 条
            draw(img, g.x, g.y, g.opening, g.jaws, g.theta, (255, 160, 0), 2)
        for c in cands[:3]:                            # 模型预测前 3 个
            draw(img, c["x"], c["y"], c["width"], c["height"], c["theta"], (0, 220, 0), 3)
            cv2.putText(img, "%.2f" % c["score"], (int(c["x"]) + 6, int(c["y"]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(img, "blue=GT  green=%s pred" % detector.name, (20, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        tiles.append(img)

    if not tiles:
        print("[fail] 没有可绘制的场景")
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(tiles))
    print("可视化 -> %s（%d 个场景并排）" % (out, len(tiles)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
