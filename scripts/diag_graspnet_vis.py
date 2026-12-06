#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断可视化：GraspNet 样本上 GT 质量图 vs 模型预测质量图与抓取框。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import rect_corners  # noqa: E402
from src.infer.grasps import from_quality_map  # noqa: E402
from src.models.ggcnn import GGCNN  # noqa: E402

DATA = Path("/root/ggcnn_graspnet")
MODEL = Path("outputs/model/ggcnn_graspnet.pth")
OUT = Path("outputs/diag_graspnet_vis.png")
WMAX = 150.0
N = 4

index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
objs = sorted({it["object"] for it in index})
step = max(1, len(objs) // 2)
held = set(objs[::step][:2])
train = [it for it in index if it["object"] not in held]

model = GGCNN()
model.load_state_dict(torch.load(MODEL, map_location="cpu"))
model.eval()

cfg_pred = {"grasp": {"topk": 3, "score_threshold": 0.1, "nms_distance_px": 40,
                      "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                      "max_grasp_width_px": WMAX}}
cfg_gt = {"grasp": {"topk": 5, "score_threshold": 0.0, "nms_distance_px": 30,
                    "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                    "max_grasp_width_px": WMAX}}


def heat(q):
    q = np.clip(q, 0, 1)
    return cv2.applyColorMap((q * 255).astype(np.uint8), cv2.COLORMAP_JET)


def draw_box(img, c, color):
    pts = rect_corners(c["x"], c["y"], c["theta"], c["width"], c["width"] * 0.3)
    cv2.drawContours(img, [pts.astype(np.int32)], 0, color, 2)


rows = []
for it in train[:N]:
    z = np.load(DATA / it["file"])
    depth = torch.from_numpy(z["depth"]).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        pred = model(depth)[0].numpy()
    pc = from_quality_map(pred[0], pred[1], pred[2], pred[3] * WMAX, cfg_pred)
    gc = from_quality_map(z["quality"], z["sin2"], z["cos2"], z["width"] * WMAX, cfg_gt)

    d = z["depth"]
    d8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    d3 = cv2.cvtColor(d8, cv2.COLOR_GRAY2BGR)
    gt_q = heat(z["quality"])
    pd_q = heat(pred[0])
    overlay = d3.copy()
    for g in gc:
        draw_box(overlay, g, (0, 200, 0))
    for p in pc:
        draw_box(overlay, p, (0, 0, 255))
    cv2.putText(overlay, "green=GT red=pred", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    rows.append(np.hstack([d3, gt_q, pd_q, overlay]))

OUT.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUT), np.vstack(rows))
print("可视化 ->", OUT)
