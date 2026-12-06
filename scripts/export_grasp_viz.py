#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出一帧的可视化数据：彩色点云 + 预测抓取位姿 + GT 位姿。

为什么单独写一个脚本：评测脚本只落 2D 指标，可视化需要
「原始 1280×720 深度 → 相机坐标点云」和「300×300 预测 → 原图 → 3D 位姿」，
两套坐标换算只在展示时用，放进 eval 会污染评测逻辑。

用法：
  python scripts/export_grasp_viz.py --data /root/ggcnn_graspnet \
      --model outputs/model/ggcnn_graspnet.pth --raw data/raw/graspnet \
      --out outputs/viz/grasp_viz.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_graspnet import (  # noqa: E402
    WIDTH_MAX_PX, angle_diff, holdout_split, iou_rotated,
)
from src.data.graspnet import read_camk, read_depth_m  # noqa: E402
from src.infer.grasps import from_quality_map  # noqa: E402
from src.models.ggcnn import GGCNN  # noqa: E402

CFG_PRED = {"grasp": {"topk": 5, "score_threshold": 0.1, "nms_distance_px": 40,
                      "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                      "max_grasp_width_px": WIDTH_MAX_PX}}
CFG_GT = {"grasp": {"topk": 20, "score_threshold": 0.0, "nms_distance_px": 30,
                    "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                    "max_grasp_width_px": WIDTH_MAX_PX}}


def depth_at(depth: np.ndarray, u: float, v: float, r: int = 3) -> float:
    """取邻域内有效深度的中值，避开单像素空洞。"""
    v0, v1 = max(0, int(v) - r), min(depth.shape[0], int(v) + r + 1)
    u0, u1 = max(0, int(u) - r), min(depth.shape[1], int(u) + r + 1)
    valid = depth[v0:v1, u0:u1]
    valid = valid[valid > 0]
    return float(np.median(valid)) if valid.size else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/ggcnn_graspnet")
    ap.add_argument("--model", default="outputs/model/ggcnn_graspnet.pth")
    ap.add_argument("--raw", default="data/raw/graspnet")
    ap.add_argument("--eval", default="outputs/metrics/ggcnn_eval_graspnet.json")
    ap.add_argument("--out", default="outputs/viz/grasp_viz.json")
    ap.add_argument("--holdout-objects", type=int, default=2)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--stride", type=int, default=5, help="点云下采样步长，越小越密")
    ap.add_argument("--row-index", type=int, default=-1,
                    help="直接指定留出集里的第 i 帧（与评测 json rows 顺序一致）")
    ap.add_argument("--min-depth", type=float, default=0.15)
    ap.add_argument("--max-depth", type=float, default=2.0)
    args = ap.parse_args()

    index = json.loads((Path(args.data) / "index.json").read_text(encoding="utf-8"))
    val_items, _ = holdout_split(index, args.holdout_objects)
    rows = json.loads(Path(args.eval).read_text(encoding="utf-8"))["rows"]
    if len(rows) != len(val_items):
        print("[warn] 评测行数 %d 与留出样本 %d 不一致，改用逐条扫描"
              % (len(rows), len(val_items)))

    # 挑一帧展示：默认取「成功且 IoU 最高」；也可用 --row-index 显式指定
    if args.row_index >= 0:
        best_i = args.row_index
    else:
        best_i, best_iou = -1, -1.0
        for i, r in enumerate(rows[:len(val_items)]):
            if r.get("success") and float(r.get("iou", 0)) > best_iou:
                best_i, best_iou = i, float(r.get("iou", 0))
        if best_i < 0:
            best_i = 0
            print("[warn] 留出集没有成功样本，退化为第 0 帧")
    item = val_items[best_i]
    print("选中帧: %s   frame=%s   eval_iou=%s"
          % (item["scene_id"], item["frame"], rows[best_i].get("iou")))

    # 1) 模型预测（300×300 口径）
    z = np.load(Path(args.data) / item["file"])
    model = GGCNN()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(z["depth"]).unsqueeze(0).unsqueeze(0))[0].numpy()
    preds300 = from_quality_map(pred[0], pred[1], pred[2], pred[3] * WIDTH_MAX_PX, CFG_PRED)
    gts300 = from_quality_map(z["quality"], z["sin2"], z["cos2"],
                              z["width"] * WIDTH_MAX_PX, CFG_GT)

    # 2) 原始深度与内参
    scene, cam = item["scene_id"].split("/")
    cdir = Path(args.raw) / "scenes" / scene / cam
    depth = read_depth_m(cdir, item["frame"])
    K = read_camk(cdir)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    h, w = depth.shape
    s = args.size / float(max(h, w))
    nh, nw = int(round(h * s)), int(round(w * s))
    pad_t, pad_l = (args.size - nh) // 2, (args.size - nw) // 2

    def to_orig(x300: float, y300: float):
        return (x300 - pad_l) / s, (y300 - pad_t) / s

    def to_cam(u: float, v: float, z_m: float):
        return ((u - cx) * z_m / fx, (v - cy) * z_m / fy, z_m)

    def cands_to_3d(cands: list[dict]):
        out = []
        for idx, c in enumerate(cands):
            u, v = to_orig(c["x"], c["y"])
            if not (0 <= u < w and 0 <= v < h):
                continue
            zm = depth_at(depth, u, v)
            if zm <= 0:
                continue
            X, Y, Z = to_cam(u, v, zm)
            width_m = (c["width"] / s) * zm / fx
            out.append({"idx": idx,
                        "x": round(X, 4), "y": round(Y, 4), "z": round(Z, 4),
                        "theta": round(float(c["theta"]), 2),
                        "width": round(float(width_m), 4),
                        "score": round(float(c["score"]), 3),
                        "px": [round(u, 1), round(v, 1)]})
        return out

    # 按评测同一口径找出「哪一条预测 + 哪一条 GT」让这帧判定成功，
    # 可视化里只给这一对标很高亮，避免观众以为所有候选都对得上
    best_match_iou, best_pi, best_gi = 0.0, -1, -1
    for j, g in enumerate(gts300):
        for pi, p in enumerate(preds300):
            iou = iou_rotated((p["x"], p["y"], p["theta"], p["width"], p["width"] * 0.3),
                              (g["x"], g["y"], g["theta"], g["width"], g["width"] * 0.3),
                              args.size)
            if iou > best_match_iou:
                best_match_iou, best_pi, best_gi = iou, pi, j
    best_match_angle = (angle_diff(preds300[best_pi]["theta"], gts300[best_gi]["theta"])
                        if best_pi >= 0 and best_gi >= 0 else -1.0)

    preds3d = cands_to_3d(preds300)
    gts3d = cands_to_3d(gts300)
    for p in preds3d:
        p["matched"] = int(p["idx"] == best_pi)
    for g in gts3d:
        g["matched"] = int(g["idx"] == best_gi)

    # 3) 彩色点云：按 RGB 着色，没有 rgb 时退化为按深度着色
    rgb_p = cdir / "rgb" / (item["frame"] + ".png")
    rgb = cv2.imread(str(rgb_p)) if rgb_p.exists() else None
    if rgb is not None:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    pts, cols = [], []
    st = max(1, args.stride)
    for v in range(0, h, st):
        for u in range(0, w, st):
            zm = float(depth[v, u])
            if zm <= args.min_depth or zm >= args.max_depth:
                continue
            X = (u - cx) * zm / fx
            Y = (v - cy) * zm / fy
            pts.append((round(X, 4), round(-Y, 4), round(zm, 4)))
            if rgb is not None:
                r, g, b = rgb[v, u]
                cols.append("#%02x%02x%02x" % (int(r), int(g), int(b)))
            else:
                t = (zm - args.min_depth) / (args.max_depth - args.min_depth)
                g8 = int(255 * max(0.0, min(1.0, t)))
                cols.append("#%02x%02x%02x" % (g8, g8, g8))

    data = {
        "meta": {
            "scene": item["scene_id"], "frame": item["frame"],
            "eval_iou": rows[best_i].get("iou"), "eval_success": rows[best_i].get("success"),
            "n_points": len(pts), "image_hw": [h, w],
            "cam_k": [round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3)],
            "size300": args.size, "scale": round(s, 6),
            "pad": [pad_l, pad_t],
            "matched_gt_iou": round(best_match_iou, 4),
            "matched_pred_index": best_pi,
            "matched_gt_index": best_gi,
            "matched_angle_diff": round(float(best_match_angle), 2),
            "note": "预测基于 1200 张自建标注子集训练的模型，指标仅链路验证",
        },
        "points": pts,
        "colors": cols,
        "preds": preds3d,
        "gts": gts3d,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    print("点云 %d 个点｜预测 %d 条｜GT %d 条" % (len(pts), len(preds3d), len(gts3d)))
    print("写出 %s（%.1f MB）" % (out, out.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
