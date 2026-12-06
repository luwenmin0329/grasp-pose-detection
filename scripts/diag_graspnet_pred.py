#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：逐张对比 GraspNet 留出集上的预测候选与 GT 候选。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infer.grasps import from_quality_map  # noqa: E402
from src.models.ggcnn import GGCNN  # noqa: E402

DATA = Path("/root/ggcnn_graspnet")
MODEL = Path("outputs/model/ggcnn_graspnet.pth")
WMAX = 150.0

index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
objs = sorted({it["object"] for it in index})
n = 2
step = max(1, len(objs) // n)
held = set(objs[::step][:n])
val = [it for it in index if it["object"] in held]
print("val:", len(val), "held:", held)

model = GGCNN()
model.load_state_dict(torch.load(MODEL, map_location="cpu"))
model.eval()

cfg_pred = {"grasp": {"topk": 1, "score_threshold": 0.1, "nms_distance_px": 40,
                      "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                      "max_grasp_width_px": WMAX}}
cfg_gt = {"grasp": {"topk": 5, "score_threshold": 0.0, "nms_distance_px": 30,
                    "angle_tolerance_deg": 30, "min_grasp_width_px": 10,
                    "max_grasp_width_px": WMAX}}

for it in val[:12]:
    z = np.load(DATA / it["file"])
    depth = torch.from_numpy(z["depth"]).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        pred = model(depth)[0].numpy()
    pc = from_quality_map(pred[0], pred[1], pred[2], pred[3] * WMAX, cfg_pred)
    gc = from_quality_map(z["quality"], z["sin2"], z["cos2"], z["width"] * WMAX, cfg_gt)
    p = pc[0] if pc else None
    g = gc[0] if gc else None
    qpred = float(pred[0].max())
    print("\n%s" % it["file"])
    print("  pred quality max=%.3f" % qpred,
          "pred=", None if p is None else
          (round(p["x"], 1), round(p["y"], 1), round(p["theta"], 1),
           round(p["width"], 1), round(p["score"], 3)))
    print("  gt  =", None if g is None else
          (round(g["x"], 1), round(g["y"], 1), round(g["theta"], 1),
           round(g["width"], 1), round(g["score"], 3)),
          " n_gt=", len(gc))
