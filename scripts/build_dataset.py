#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 Jacquard 场景转成 GG-CNN 训练样本（300×300，4 通道标签图）。

用法：
  python scripts/build_dataset.py --size 300 --out data/processed/ggcnn

产出每个场景一个 .npz：depth / quality / sin2 / cos2 / width / mask，
外加 index.json 记录文件与场景的对应关系。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import Grasp, grasps_to_maps, list_scenes, parse_grasps, read_depth  # noqa: E402

WIDTH_MAX_PX = 150.0      # 宽度归一化基准（300 尺度下的最大夹爪开口）


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--out", default="data/processed/ggcnn")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    scenes = list_scenes(args.root)
    if args.limit:
        scenes = scenes[:args.limit]
    if not scenes:
        print("[fail] 没有场景，先解压数据")
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    skipped = 0

    for i, s in enumerate(scenes):
        depth = read_depth(s["depth"]) if s["depth"] else None
        if depth is None or depth.size == 0:
            skipped += 1
            continue
        h, w = depth.shape[:2]
        scale = args.size / float(w)

        # 深度：无效像素（<=0 / NaN）先用邻域中值补齐，再 resize
        d = depth.astype(np.float32).copy()
        bad = ~np.isfinite(d) | (d <= 0)
        if bad.any():
            d[bad] = np.nanmedian(d[~bad]) if (~bad).any() else 0.0
        d300 = cv2.resize(d, (args.size, args.size), interpolation=cv2.INTER_AREA)

        # 逐图标准化：消除不同场景的绝对深度差异
        std = float(d300.std())
        d_norm = (d300 - float(d300.mean())) / (std if std > 1e-6 else 1.0)

        # 标注按同一比例缩放后再栅格化，避免 1024 -> 300 的量化误差
        raw = parse_grasps(s["grasps"])
        scaled = [Grasp(g.x * scale, g.y * scale, g.theta,
                        g.opening * scale, g.jaws * scale) for g in raw]
        maps = grasps_to_maps(scaled, args.size, args.size)

        quality = maps["quality"]
        mask = (quality > 0.5).astype(np.float32)
        # 宽度归一化到 0~1
        width_norm = np.clip(maps["width"] / WIDTH_MAX_PX, 0.0, 1.0).astype(np.float32)

        name = "scene_%03d.npz" % i
        np.savez_compressed(
            out / name,
            depth=d_norm.astype(np.float32),
            quality=quality.astype(np.float32),
            sin2=maps["sin2"].astype(np.float32),
            cos2=maps["cos2"].astype(np.float32),
            width=width_norm,
            mask=mask,
        )
        index.append({"file": name, "scene_id": s["id"], "object": s["object"],
                      "n_grasps": len(raw), "pos_ratio": float(mask.mean())})

    with open(out / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print("写出 %d 个样本（跳过 %d 个）-> %s" % (len(index), skipped, out))
    if index:
        ratios = [it["pos_ratio"] for it in index]
        print("正样本占比: min=%.2f%% mean=%.2f%% max=%.2f%%"
              % (min(ratios) * 100, float(np.mean(ratios)) * 100, max(ratios) * 100))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
