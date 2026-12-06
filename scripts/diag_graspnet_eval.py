#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总 GraspNet 评测结果分布，排查低准确率原因。"""
import json
from pathlib import Path

import numpy as np

p = Path("outputs/metrics/ggcnn_eval_graspnet.json")
d = json.loads(p.read_text(encoding="utf-8"))
r = d["rows"]
print("n =", len(r))

n_gt = [x.get("n_gt", 0) for x in r]
iou = [x.get("iou", 0.0) for x in r]
da = [x.get("angle_diff", 99.0) for x in r]
reasons = {}
for x in r:
    reasons[x.get("reason", "ok")] = reasons.get(x.get("reason", "ok"), 0) + 1

print("n_gt mean/min/max = %.2f / %d / %d" % (np.mean(n_gt), min(n_gt), max(n_gt)))
print("iou mean/median/max = %.3f / %.3f / %.3f" % (np.mean(iou), np.median(iou), max(iou)))
print("angle mean/median/max = %.1f / %.1f / %.1f" % (np.mean(da), np.median(da), max(da)))
print("iou>0.1:", sum(v > 0.1 for v in iou), " angle<30:", sum(v < 30 for v in da))
print("reasons:", reasons)

# 打印 IoU 最高的 8 张，看预测是否落在合理位置
best = sorted(r, key=lambda x: -x.get("iou", 0))[:8]
for x in best:
    print("  iou=%.3f da=%s n_gt=%d pred=%s" % (
        x.get("iou", 0), x.get("angle_diff", "-"), x.get("n_gt", 0), x.get("pred")))
