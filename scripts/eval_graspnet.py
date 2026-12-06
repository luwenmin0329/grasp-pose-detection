#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评测 GraspNet 子集上的 image-wise 抓取准确率。

和 eval_ggcnn.py 的口径一致：预测抓取与任一 GT 抓取 IoU>0.25 且角度差<30° 记成功。
两处为 GraspNet 做的适配：
  1. 留出方式复刻训练脚本的 --holdout-objects：整 scene 留出，不用「每物体前 k 帧」，
     避免同一次摆放的帧跨训练/验证造成指标虚高；
  2. GT 不回原始目录读（自建标注没有独立 GT 文件），直接从 npz 的 GT 栅格标签
     （quality/sin2/cos2/width）解码出候选，再和预测候选算 IoU。

用法：
  python scripts/eval_graspnet.py --model outputs/model/ggcnn_graspnet.pth \
      --data /root/ggcnn_graspnet --holdout-objects 2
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
from src.infer.grasps import from_quality_map  # noqa: E402
from src.models.ggcnn import GGCNN  # noqa: E402

IOU_THR = 0.25
ANGLE_THR = 30.0
WIDTH_MAX_PX = 150.0


def rect_mask(x, y, theta, opening, jaws, size):
    m = np.zeros((size, size), np.uint8)
    corners = _rect_corners(x, y, theta, opening, jaws).astype(np.int32)
    if len(corners) == 0:
        return m.astype(bool)
    cv2.fillPoly(m, [corners], 1)
    return m.astype(bool)


def _rect_corners(x, y, theta, opening, jaws):
    """矩形四角：opening 为夹爪开口（沿 theta 方向），jaws 为厚度。"""
    import math

    th = math.radians(theta)
    dx, dy = math.cos(th) * opening / 2, math.sin(th) * opening / 2
    px, py = -math.sin(th) * jaws / 2, math.cos(th) * jaws / 2
    return np.array([
        [x - dx - px, y - dy - py],
        [x + dx - px, y + dy - py],
        [x + dx + px, y + dy + py],
        [x - dx + px, y - dy + py],
    ])


def iou_rotated(a, b, size):
    ma, mb = rect_mask(*a, size=size), rect_mask(*b, size=size)
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    return float(inter) / float(union) if union else 0.0


def angle_diff(a, b):
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def holdout_split(index: list[dict], n_obj: int):
    """与 train_ggcnn.py 的整场景留出逻辑一致。"""
    by_obj: dict[str, list[dict]] = {}
    for it in index:
        by_obj.setdefault(it["object"], []).append(it)
    objs = sorted(by_obj)
    if n_obj <= 0 or len(objs) <= 1:
        return [], index
    n = min(n_obj, len(objs) - 1)
    step = max(1, len(objs) // n)
    held = set(objs[::step][:n])
    val = [it for o in objs if o in held for it in by_obj[o]]
    train = [it for o in objs if o not in held for it in by_obj[o]]
    return val, train


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/model/ggcnn_graspnet.pth")
    ap.add_argument("--data", default="/root/ggcnn_graspnet")
    ap.add_argument("--holdout-objects", type=int, default=2)
    ap.add_argument("--split", choices=("val", "train", "all"), default="val")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--out", default="outputs/metrics/ggcnn_eval_graspnet.json")
    args = ap.parse_args()

    index = json.loads((Path(args.data) / "index.json").read_text(encoding="utf-8"))
    val_items, train_items = holdout_split(index, args.holdout_objects)
    if args.split == "val":
        eval_items = val_items
    elif args.split == "train":
        eval_items = train_items
    else:
        eval_items = index
    print("留出场景：%d 个样本｜评测 %d 张（%s）" % (args.holdout_objects, len(eval_items), args.split))

    model = GGCNN()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()

    cfg_pred = {"grasp": {"topk": 5, "score_threshold": 0.1, "nms_distance_px": 40,
                          "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                          "max_grasp_width_px": WIDTH_MAX_PX}}
    cfg_gt = {"grasp": {"topk": 20, "score_threshold": 0.0, "nms_distance_px": 30,
                        "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                        "max_grasp_width_px": WIDTH_MAX_PX}}

    rows, n_success = [], 0
    for it in eval_items:
        z = np.load(Path(args.data) / it["file"])
        depth = torch.from_numpy(z["depth"]).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            pred = model(depth)[0].numpy()

        pc = from_quality_map(pred[0], pred[1], pred[2], pred[3] * WIDTH_MAX_PX, cfg_pred)
        # GT 候选来自栅格标签
        gt_cands = from_quality_map(z["quality"], z["sin2"], z["cos2"],
                                    z["width"] * WIDTH_MAX_PX, cfg_gt)
        if not pc:
            rows.append({"scene": it["scene_id"], "success": False, "reason": "无预测候选"})
            continue
        if not gt_cands:
            rows.append({"scene": it["scene_id"], "success": False, "reason": "无 GT 候选"})
            continue

        best_iou, best_da, best_p = 0.0, 180.0, pc[0]
        for p in pc:
            for g in gt_cands:
                iou = iou_rotated((p["x"], p["y"], p["theta"], p["width"], p["width"] * 0.3),
                                  (g["x"], g["y"], g["theta"], g["width"], g["width"] * 0.3),
                                  args.size)
                da = angle_diff(p["theta"], g["theta"])
                if iou > best_iou:
                    best_iou, best_da, best_p = iou, da, p

        ok = (best_iou >= IOU_THR) and (best_da <= ANGLE_THR)
        n_success += int(ok)
        rows.append({"scene": it["scene_id"], "success": ok,
                     "iou": round(best_iou, 4), "angle_diff": round(best_da, 2),
                     "pred": {"x": round(best_p["x"], 1), "y": round(best_p["y"], 1),
                              "theta": round(best_p["theta"], 1), "width": round(best_p["width"], 1)},
                     "n_gt": len(gt_cands)})

    total = len(rows)
    acc = n_success / total if total else 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"image_wise_accuracy": round(acc, 4), "n": total,
                   "holdout_scenes": args.holdout_objects,
                   "iou_thr": IOU_THR, "angle_thr": ANGLE_THR,
                   "note": "自建 4-DoF 标注；指标基于整场景留出集，样本量有限",
                   "rows": rows}, f, ensure_ascii=False, indent=2)

    print("image-wise 准确率: %.1f%% (%d/%d)" % (acc * 100, n_success, total))
    print("结果 -> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
