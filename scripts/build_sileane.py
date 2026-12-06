#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 Siléane 数据集转成 GG-CNN 训练样本（300×300，4 通道标签图）。

用法：
  python scripts/build_sileane.py --root data/raw/sileane --out data/processed/ggcnn_sileane

产出与 build_dataset.py 完全同格式的 npz（depth/quality/sin2/cos2/width/mask）
+ index.json（object 字段为 dataset 名，供 train_ggcnn.py 的按物体分层划分使用）。

关键区别：Siléane 没有抓取矩形标注，标签由 src/data/sileane.py 在可见
实例 mask 内**几何生成**（覆盖率、开口宽度、指爪厚度三条物理判据）。
所以这批标签要标注为「几何启发式生成」，不能宣称是人工标注。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.sileane import (  # noqa: E402
    build_maps, fit_square, list_scenes, masks_to_grasps, read_camera_params,
    read_depth_m, read_gt, read_segmentation,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/sileane")
    ap.add_argument("--out", default="data/processed/ggcnn_sileane")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 个场景（增量试跑用）")
    ap.add_argument("--min-opening", type=float, default=20.0,
                    help="300 尺度下的最小开口（像素）")
    ap.add_argument("--min-visible", type=int, default=60,
                    help="实例可见像素少于此值直接跳过（遮挡太严重）")
    args = ap.parse_args()

    scenes = list_scenes(args.root)
    if args.limit:
        scenes = scenes[:args.limit]
    if not scenes:
        print("[fail] 没有场景。确认目录结构为 <root>/<dataset>/{camera_params.txt,depth,segmentation,gt}")
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    skipped_depth = 0
    no_label = 0

    for i, s in enumerate(scenes):
        try:
            cam = read_camera_params(s["camera"])
            depth = read_depth_m(s["depth"], cam)
            seg = read_segmentation(s["segmentation"])
            gt = read_gt(s["gt"])
        except Exception as e:
            skipped_depth += 1
            print("[skip] %s: %s" % (s["id"], e))
            continue

        valid = depth > 0
        if valid.sum() < 1000:
            skipped_depth += 1
            continue

        # 等比缩放到 300 并居中补边（不能直接拉伸，否则 θ 与 opening 失真）
        d300, seg300, _ = fit_square(depth, seg, [], size=args.size)

        grasps, _ = masks_to_grasps(
            seg300, gt, min_visible_px=args.min_visible,
            min_opening=args.min_opening, keep_top=30,
        )
        if not grasps:
            no_label += 1
            continue

        maps = build_maps(grasps, args.size, args.size)
        mask = (maps["quality"] > 0.5).astype(np.float32)
        if mask.sum() < 50:
            no_label += 1
            continue

        # 深度：无效像素用有效值中位数补齐，再逐图标准化
        d = d300.astype(np.float32).copy()
        bad = ~np.isfinite(d) | (d <= 0)
        if bad.any():
            d[bad] = float(np.median(d[~bad])) if (~bad).any() else 0.0
        std = float(d.std())
        d_norm = (d - float(d.mean())) / (std if std > 1e-6 else 1.0)

        name = "sileane_%04d.npz" % i
        np.savez_compressed(
            out / name,
            depth=d_norm.astype(np.float32),
            quality=maps["quality"],
            sin2=maps["sin2"],
            cos2=maps["cos2"],
            width=maps["width"],
            mask=mask,
        )
        index.append({
            "file": name,
            "scene_id": s["id"],
            "object": s["object"],
            "n_grasps": len(grasps),
            "pos_ratio": float(mask.mean()),
            "label_source": "geometric_heuristic",
        })

    with open(out / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print("写出 %d 个样本（深度无效跳过 %d / 无标签跳过 %d）-> %s"
          % (len(index), skipped_depth, no_label, out))
    if index:
        ratios = [it["pos_ratio"] for it in index]
        n_g = [it["n_grasps"] for it in index]
        print("正样本占比: min=%.2f%% mean=%.2f%% max=%.2f%%"
              % (min(ratios) * 100, float(np.mean(ratios)) * 100, max(ratios) * 100))
        print("每场景抓取数: min=%d mean=%.1f max=%d"
              % (min(n_g), float(np.mean(n_g)), max(n_g)))
        objs = sorted({it["object"] for it in index})
        print("物体/零件组数: %d -> %s" % (len(objs), ", ".join(objs[:12])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
