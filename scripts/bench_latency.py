#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ONNX 端到端延迟基准（CPU）。

分三段计时，避免把"模型推理快"和"整条链路快"混为一谈：
  预处理（读深度 + resize + 标准化）
  推理（ONNX Runtime 前向）
  解码（质量图取峰值 + NMS）

用法：
  python scripts/bench_latency.py --onnx outputs/model/ggcnn.onnx --runs 30
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import read_depth                      # noqa: E402
from src.infer.grasps import from_quality_map                 # noqa: E402


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(p * (len(xs) - 1)))))
    return xs[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="outputs/model/ggcnn.onnx")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--out", default="outputs/metrics/latency.json")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    dummy = np.random.randn(1, 1, args.size, args.size).astype(np.float32)
    for _ in range(5):                      # 预热，避免首次分配内存的耗时混进统计
        sess.run(None, {iname: dummy})

    t_pre, t_inf, t_dec = [], [], []
    rng = np.random.default_rng(0)

    for _ in range(args.runs):
        depth = rng.uniform(1.4, 1.6, size=(1024, 1024)).astype(np.float32)

        t0 = time.perf_counter()
        import cv2
        d = cv2.resize(depth, (args.size, args.size), interpolation=cv2.INTER_AREA)
        std = float(d.std())
        x = ((d - float(d.mean())) / (std if std > 1e-6 else 1.0))[None, None, :, :].astype(np.float32)
        t_pre.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        out = sess.run(None, {iname: x})[0][0]
        t_inf.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        from_quality_map(out[0], out[1], out[2], out[3] * 150.0, cfg)
        t_dec.append(time.perf_counter() - t0)

    def summarize(name, xs):
        ms = [v * 1000 for v in xs]
        return {"stage": name, "p50_ms": round(pct(ms, 0.5), 2),
                "p95_ms": round(pct(ms, 0.95), 2), "mean_ms": round(statistics.mean(ms), 2)}

    stages = [summarize("预处理", t_pre), summarize("推理", t_inf), summarize("解码", t_dec)]
    total = [a + b + c for a, b, c in zip(t_pre, t_inf, t_dec)]
    stages.append(summarize("端到端", total))

    onnx_mb = Path(args.onnx).stat().st_size / 1e6 if Path(args.onnx).exists() else 0
    result = {"runs": args.runs, "input": "1x1x%dx%d" % (args.size, args.size),
              "onnx_mb": round(onnx_mb, 2),
              "providers": sess.get_providers(), "stages": stages,
              "note": "CPU 单线程，未做量化；解码为纯 Python 实现，是大头，可优化"}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    for s in stages:
        print("%-6s p50=%6.2f ms  p95=%6.2f ms  mean=%6.2f ms"
              % (s["stage"], s["p50_ms"], s["p95_ms"], s["mean_ms"]))
    print("模型体积 %.2f MB -> %s" % (onnx_mb, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
