#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出 GG-CNN 到 ONNX，并用 onnxruntime 校验数值一致。

用法：
  python scripts/export_onnx.py --model outputs/model/ggcnn.pth --out outputs/model/ggcnn.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.ggcnn import GGCNN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/model/ggcnn.pth")
    ap.add_argument("--out", default="outputs/model/ggcnn.onnx")
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    model = GGCNN()
    state = torch.load(args.model, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 1, args.size, args.size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["depth"], output_names=["grasp_maps"],
        opset_version=args.opset, do_constant_folding=True,
        dynamo=False,          # 走老导出器，避开 torch 新版对 onnxscript 的依赖
    )

    # 数值一致性校验：ONNX 与 torch 的最大绝对误差应 < 1e-4
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["grasp_maps"], {"depth": dummy.numpy()})[0]
        with torch.no_grad():
            torch_out = model(dummy).numpy()
        max_err = float(np.abs(ort_out - torch_out).max())
        print("ONNX 导出完成：%s（%.2f MB）" % (out_path, out_path.stat().st_size / 1e6))
        print("数值一致性：max_abs_err=%.2e" % max_err)
        if max_err > 1e-4:
            print("[warn] 误差偏大，检查导出配置")
    except ImportError:
        print("ONNX 导出完成，但没装 onnxruntime，跳过一致性校验")

    sizes = {"pth_mb": round(Path(args.model).stat().st_size / 1e6, 2),
             "onnx_mb": round(out_path.stat().st_size / 1e6, 2),
             "input": "1x1x%dx%d" % (args.size, args.size), "opset": args.opset}
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(sizes, f, ensure_ascii=False, indent=2)
    print("体积: %s" % sizes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
