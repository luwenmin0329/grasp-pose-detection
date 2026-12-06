#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评测 GG-CNN：image-wise 抓取准确率。

判定口径（与 Cornell/Jacquard 论文一致）：
  预测抓取与任一 GT 抓取的 IoU > 0.25，且角度差 < 30° -> 该图判为成功。
比 object-wise 宽松，是可复现、可对比的标准口径。

用法：
  python scripts/eval_ggcnn.py --model outputs/model/ggcnn.pth
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import Grasp, list_scenes, parse_grasps, rect_corners  # noqa: E402
from src.infer.grasps import from_quality_map                                # noqa: E402
from src.models.ggcnn import GGCNN                                           # noqa: E402

IOU_THR = 0.25
ANGLE_THR = 30.0


def rect_mask(x, y, theta, opening, jaws, size):
    m = np.zeros((size, size), np.uint8)
    corners = rect_corners(x, y, theta, opening, jaws).astype(np.int32)
    cv2.fillPoly(m, [corners], 1)
    return m.astype(bool)


def iou_rotated(a, b, size) -> float:
    ma = rect_mask(*a, size=size)
    mb = rect_mask(*b, size=size)
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    return float(inter) / float(union) if union else 0.0


def angle_diff(a: float, b: float) -> float:
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/model/ggcnn.pth")
    ap.add_argument("--data", default="data/processed/ggcnn")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--out", default="outputs/metrics/ggcnn_eval.json")
    ap.add_argument("--val-only", action="store_true",
                    help="只在留出集上评测（与 train_ggcnn.py 的分层切法一致）")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    args = ap.parse_args()

    index = json.loads((Path(args.data) / "index.json").read_text(encoding="utf-8"))
    scenes = {s["id"]: s for s in list_scenes(args.root)}

    if args.val_only:
        # 复刻训练脚本的分层逻辑：按物体分组，每组取前 k 个作验证
        by_obj: dict[str, list[dict]] = {}
        for it in index:
            by_obj.setdefault(it["object"], []).append(it)
        val_items = []
        for obj, items in by_obj.items():
            k = max(1, int(round(len(items) * args.val_ratio))) if len(by_obj) > 1 else 0
            val_items += items[:k]
        index = val_items
        print("只在留出集评测：%d 个样本" % len(index))

    model = GGCNN()
    state = torch.load(args.model, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    cfg = {"grasp": {"topk": 1, "score_threshold": 0.1, "nms_distance_px": 40,
                     "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                     "max_grasp_width_px": 150}}

    rows = []
    n_success = 0
    for it in index:
        scene = scenes.get(it["scene_id"])
        if scene is None:
            continue
        z = np.load(Path(args.data) / it["file"])
        depth = torch.from_numpy(z["depth"]).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            pred = model(depth)[0].numpy()
        quality, sin2, cos2 = pred[0], pred[1], pred[2]
        width_px = pred[3] * 150.0          # 还原到像素

        cands = from_quality_map(quality, sin2, cos2, width_px, cfg)
        if not cands:
            rows.append({"scene": it["scene_id"], "success": False, "reason": "无候选"})
            continue

        # GT 缩放到 300 坐标系
        raw = parse_grasps(scene["grasps"])
        scale = args.size / 1024.0
        gt = [(g.x * scale, g.y * scale, g.theta, g.opening * scale, g.jaws * scale)
              for g in raw]

        best = cands[0]
        best_iou, best_da = 0.0, 180.0
        for g in gt:
            iou = iou_rotated((best["x"], best["y"], best["theta"], best["width"],
                               best["width"] * 0.3), g, args.size)
            da = angle_diff(best["theta"], g[2])
            if iou > best_iou:
                best_iou, best_da = iou, da

        ok = (best_iou >= IOU_THR) and (best_da <= ANGLE_THR)
        n_success += int(ok)
        rows.append({"scene": it["scene_id"], "success": ok,
                     "iou": round(best_iou, 4), "angle_diff": round(best_da, 2),
                     "pred": {"x": round(best["x"], 1), "y": round(best["y"], 1),
                              "theta": round(best["theta"], 1),
                              "width": round(best["width"], 1)},
                     "n_gt": len(gt)})

    total = len(rows)
    acc = n_success / total if total else 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"image_wise_accuracy": round(acc, 4), "n": total,
                   "iou_thr": IOU_THR, "angle_thr": ANGLE_THR,
                   "note": "样本量很小（个位数到十几张），该指标只证明评测链路可跑，"
                           "不能作为模型性能结论",
                   "rows": rows}, f, ensure_ascii=False, indent=2)

    print("image-wise 准确率: %.1f%% (%d/%d)" % (acc * 100, n_success, total))
    for r in rows:
        print("  %s  success=%s iou=%.3f dAngle=%s"
              % (r["scene"][:46], r["success"], r.get("iou", 0),
                 r.get("angle_diff", "-")))
    print("结果 -> %s" % out)
    print("注意：样本 %d 张，指标不能作为性能结论" % total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
