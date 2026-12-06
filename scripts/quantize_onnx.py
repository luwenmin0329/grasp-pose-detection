#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ONNX 动态量化（INT8）。

注意：动态量化只量化权重，激活值仍按运行时统计量化，
所以体积能降到约 1/4，但端到端延迟的加速通常只有 1.x 倍——
因为这条链路里推理本来就只占一部分，解码和前后处理不受量化影响。
报告时必须分开写"体积"和"延迟"两个数，不能笼统说"降低到 1/4"。

用法：
  python scripts/quantize_onnx.py --src outputs/model/ggcnn.onnx --dst outputs/model/ggcnn_int8.onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/model/ggcnn.onnx")
    ap.add_argument("--dst", default="outputs/model/ggcnn_int8.onnx")
    ap.add_argument("--weight-type", default="quint8", choices=["qint8", "quint8"],
                    help="UInt8 在 CPU EP 上的兼容性通常比 Int8 好")
    ap.add_argument("--reduce-range", action="store_true", default=True)
    args = ap.parse_args()

    from onnxruntime.quantization import QuantType, quantize_dynamic

    wt = QuantType.QUInt8 if args.weight_type == "quint8" else QuantType.QInt8

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        print("[fail] 源模型不存在: %s" % src)
        return 2
    dst.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(str(src), str(dst), weight_type=wt, reduce_range=args.reduce_range)

    src_mb = src.stat().st_size / 1e6
    dst_mb = dst.stat().st_size / 1e6
    stats = {
        "src_mb": round(src_mb, 2),
        "dst_mb": round(dst_mb, 2),
        "compression": round(src_mb / dst_mb, 2) if dst_mb else 0,
        "note": "动态量化只作用于权重；端到端延迟请用 bench_latency.py 对 int8 模型单独测",
    }
    with open(dst.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("量化完成: %.2f MB -> %.2f MB（%.2fx 压缩）" % (src_mb, dst_mb, stats["compression"]))
    print("下一步: python scripts/bench_latency.py --onnx %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
