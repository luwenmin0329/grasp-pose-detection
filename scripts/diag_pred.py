#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：模型到底学到了什么。

把每个样本喂给 ONNX 模型，统计预测的 quality 图在"有抓取标注"区域
和"背景区域"的平均值。两者差距越大说明模型越有判别力；
接近则说明它只是把整张图都预测成高置信（过拟合到常数）。

用法：
  python scripts/diag_pred.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    data_dir = Path("data/processed/ggcnn")
    onnx_path = Path("outputs/model/ggcnn.onnx")
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    print("%-12s %8s %8s %8s %10s" % ("scene", "in_mean", "out_mean", "gap", "gt_hit@peak"))
    gaps = []
    hits = 0
    for it in index:
        d = np.load(data_dir / it["file"])
        depth = d["depth"][None, None, :, :].astype(np.float32)
        q_true = d["quality"]
        mask = q_true > 0.5
        q_pred = sess.run(None, {iname: depth})[0][0, 0]

        in_mean = float(q_pred[mask].mean()) if mask.any() else float("nan")
        out_mean = float(q_pred[~mask].mean()) if (~mask).any() else float("nan")
        gap = in_mean - out_mean
        gaps.append(gap)

        # 预测峰值是否落在真值区域内
        py, px = np.unravel_index(int(np.argmax(q_pred)), q_pred.shape)
        hit = bool(mask[py, px])
        hits += int(hit)
        print("%-12s %8.3f %8.3f %8.3f %10s"
              % (Path(it["file"]).stem, in_mean, out_mean, gap, hit))

    print("\n平均 gap = %.3f（>0.2 才说明有判别力，接近 0 就是全图高置信）" % float(np.mean(gaps)))
    print("峰值落在真值区域内: %d/%d" % (hits, len(index)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
