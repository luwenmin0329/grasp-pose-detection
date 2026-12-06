#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 GraspNet-1Billion 场景抽帧转成 GG-CNN 训练样本。

用法：
  # 1) 先核对数据结构（第一次落地必做）
  python scripts/build_graspnet.py --root data/raw/graspnet --inspect

  # 2) 抽样转换（默认目标 5000 张，每场景均匀抽帧）
  python scripts/build_graspnet.py --root data/raw/graspnet --out data/processed/ggcnn_graspnet --target 5000

标注有两种来源：
  rect  官方 2D planar grasp 标注（scenes/*/{cam}/rect/*.npy），需要额外的 12.5GB 包
  self  没有官方 rect 时，用实例分割 label + 深度，在可见 mask 内几何生成 4-DoF 矩形
        （和 Siléane 接入用的是同一套生成器：覆盖率≥0.85、opening 取两侧连续长度、去重）

为什么要「按 scene 分层」：GraspNet 的每个 scene 都是**一次独立的料箱摆放**
（物体组合、堆叠形态都不同），同一 scene 的 256 帧几乎完全相关。按帧随机划分会让
同一次摆放的照片同时进训练和验证，指标虚高 —— 和在 Jacquard 上按场景随机划分是同一个坑。
所以 index.json 的 object 字段取 scene 名，train_ggcnn.py 现成的分层逻辑直接可用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.graspnet import (  # noqa: E402
    inspect, list_scenes, read_depth_m, read_rect, rects_to_grasps,
)
from src.data.jacquard import Grasp, grasps_to_maps  # noqa: E402
from src.data.sileane import masks_to_grasps  # noqa: E402

WIDTH_MAX_PX = 150.0


def _read_seg(cdir: Path, frame: str) -> np.ndarray:
    import cv2
    p = cdir / "label" / (frame + ".png")
    seg = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if seg is None:
        return np.zeros((0, 0), np.uint16)
    if seg.ndim == 3:
        seg = seg[..., 0]
    return seg.astype(np.uint16)


def _fit_square(depth: np.ndarray, seg: np.ndarray, size: int):
    """等比缩放到 size×size 居中补边；seg 用最近邻，避免 id 被插值搅成小数。"""
    import cv2

    h, w = depth.shape
    s = size / float(max(h, w))
    nh, nw = int(round(h * s)), int(round(w * s))
    pad_t, pad_l = (size - nh) // 2, (size - nw) // 2

    valid = depth > 0
    fill = float(np.median(depth[valid])) if valid.any() else 0.0
    d = depth.copy()
    d[~valid] = fill
    d = cv2.resize(d, (nw, nh), interpolation=cv2.INTER_AREA)
    sg = cv2.resize(seg, (nw, nh), interpolation=cv2.INTER_NEAREST)

    d_out = np.zeros((size, size), np.float32)
    s_out = np.zeros((size, size), np.uint16)
    d_out[pad_t:pad_t + nh, pad_l:pad_l + nw] = d
    s_out[pad_t:pad_t + nh, pad_l:pad_l + nw] = sg
    return d_out, s_out, s, pad_l, pad_t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/graspnet")
    ap.add_argument("--out", default="data/processed/ggcnn_graspnet")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--frames-per-scene", type=int, default=0)
    ap.add_argument("--label-mode", default="auto", choices=("auto", "rect", "self"))
    ap.add_argument("--min-grasps", type=int, default=1)
    ap.add_argument("--angle-unit", default="auto", choices=("auto", "degree", "radian"))
    ap.add_argument("--rect-swap-wh", action="store_true",
                    help="官方 rect 第 4/5 列与「开口/指长」含义相反时打开（先跑 verify_rect_labels.py 目检）")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(inspect(args.root), ensure_ascii=False, indent=2))
        return 0

    scenes = [s for s in list_scenes(args.root) if s["frames"]]
    if not scenes:
        print("[fail] 没有可用场景。确认解压路径下有 <root>/scenes/scene_*/*/depth/")
        return 2

    mode = args.label_mode
    if mode == "auto":
        mode = "rect" if any(s["has_rect"] for s in scenes) else "self"
    print("标注来源: %s｜场景 %d 个" % (mode, len(scenes)))

    is_deg = False
    if mode == "rect":
        if args.angle_unit == "auto":
            probe = read_rect(scenes[0]["dir"], scenes[0]["frames"][0])
            is_deg = bool(len(probe)) and float(np.abs(probe[:, 2]).max()) > 6.3
        else:
            is_deg = args.angle_unit == "degree"

    per_scene = args.frames_per_scene or max(1, args.target // len(scenes))
    print("每场景抽 %d 帧，预计 %d 张" % (per_scene, per_scene * len(scenes)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index, skipped = [], 0

    for si, s in enumerate(scenes):
        frames = s["frames"]
        if len(frames) > per_scene:
            idx = np.linspace(0, len(frames) - 1, per_scene).round().astype(int)
            picked = [frames[i] for i in sorted(set(idx.tolist()))]
        else:
            picked = frames

        for fr in picked:
            try:
                depth = read_depth_m(s["dir"], fr)
            except Exception as e:
                skipped += 1
                continue
            if depth.size == 0:
                skipped += 1
                continue

            if mode == "rect":
                rects = read_rect(s["dir"], fr)
                if rects.size == 0:
                    skipped += 1
                    continue
                # 官方 rect 的大物体开口可能远超 160 px，上限按原图短边放，别把大抓取误砍掉
                hw_cap = float(min(depth.shape[:2])) * 0.95
                grasps = rects_to_grasps(rects, angle_is_degree=is_deg,
                                         max_width=hw_cap, swap_wh=args.rect_swap_wh)
            else:
                seg_raw = _read_seg(s["dir"], fr)
                if seg_raw.size == 0:
                    skipped += 1
                    continue

            d300, seg300, scale, padx, pady = _fit_square(depth, seg_raw if mode == "self"
                                                          else np.zeros_like(depth, np.uint16),
                                                          args.size)

            if mode == "self":
                ids = [int(i) for i in np.unique(seg300) if i > 0]
                if not ids:
                    skipped += 1
                    continue
                grasps, _ = masks_to_grasps(
                    seg300, [{"segmentation_id": i} for i in ids],
                    min_visible_px=120, min_opening=18, step=6, n_theta=12, keep_top=30,
                )
            else:
                grasps = [Grasp(g.x * scale + padx, g.y * scale + pady, g.theta,
                                g.opening * scale, g.jaws * scale) for g in grasps]
                # 缩到 300 后太小的抓取没有监督价值（夹爪根本张不开），直接丢
                grasps = [g for g in grasps if g.opening >= 3.0]

            if len(grasps) < args.min_grasps:
                skipped += 1
                continue

            maps = grasps_to_maps(grasps, args.size, args.size)
            mask = (maps["quality"] > 0.5).astype(np.float32)
            if mask.sum() < 50:
                skipped += 1
                continue

            # 只把补边区域（depth 为 0）填成均值；背景的真实深度必须保留，
            # 抹平会让网络看不到料箱底面的起伏，等于丢了一半上下文
            if mode == "self":
                vis = seg300 > 0
                dmean = float(d300[vis].mean()) if vis.any() else float(d300.mean())
                d300 = np.where(d300 <= 0, dmean, d300).astype(np.float32)
            std = float(d300.std())
            d_norm = (d300 - float(d300.mean())) / (std if std > 1e-6 else 1.0)

            name = "graspnet_%s_%s.npz" % (s["id"].replace("/", "_"), fr)
            np.savez_compressed(
                out / name,
                depth=d_norm.astype(np.float32),
                quality=maps["quality"].astype(np.float32),
                sin2=maps["sin2"].astype(np.float32),
                cos2=maps["cos2"].astype(np.float32),
                width=np.clip(maps["width"] / WIDTH_MAX_PX, 0.0, 1.0).astype(np.float32),
                mask=mask,
            )
            index.append({
                "file": name,
                "scene_id": s["id"],
                "object": s["object"],
                "frame": fr,
                "n_grasps": len(grasps),
                "pos_ratio": float(mask.mean()),
                "label_source": "graspnet_rect" if mode == "rect" else "graspnet_selflabel",
            })

    with open(out / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print("写出 %d 个样本（跳过 %d）-> %s" % (len(index), skipped, out))
    if index:
        print("场景数 %d｜正样本 mean=%.2f%%｜每帧抓取 mean=%.1f"
              % (len({it["object"] for it in index}),
                 float(np.mean([it["pos_ratio"] for it in index])) * 100,
                 float(np.mean([it["n_grasps"] for it in index]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
