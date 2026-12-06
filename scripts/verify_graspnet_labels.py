#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抽查 GraspNet 转换样本的标签质量：把 depth 与 quality 热力图叠在一起出图。

用法：python3 scripts/verify_graspnet_labels.py --data /root/ggcnn_graspnet --n 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return ((a - lo) / (hi - lo) * 255.0).astype(np.uint8) if hi - lo > 1e-6 else np.zeros_like(a, np.uint8)


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/ggcnn_graspnet")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="outputs/graspnet_label_check.png")
    args = ap.parse_args()

    idx = json.loads((Path(args.data) / "index.json").read_text(encoding="utf-8"))
    picks = [idx[i] for i in np.linspace(0, len(idx) - 1, args.n).round().astype(int).tolist()]

    tiles = []
    for it in picks:
        z = np.load(str(Path(args.data) / it["file"]))
        depth = z["depth"]
        q = z["quality"]
        gray = cv2.cvtColor(_norm(depth), cv2.COLOR_GRAY2BGR)
        heat = cv2.applyColorMap(_norm(q), cv2.COLORMAP_JET)
        w = (q > 0.5).astype(np.float32)[..., None]
        tile = (gray * (1 - 0.55 * w) + heat * (0.55 * w)).astype(np.uint8)
        cv2.putText(tile, "%s pos=%.1f%% n=%d" % (it["scene_id"], it["pos_ratio"] * 100,
                                                  it["n_grasps"]),
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)

    rows = []
    for r in range(0, len(tiles), 2):
        pair = tiles[r:r + 2]
        if len(pair) == 2:
            rows.append(np.hstack(pair))
    grid = np.vstack(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print("写出 %s  shape=%s" % (out, grid.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
