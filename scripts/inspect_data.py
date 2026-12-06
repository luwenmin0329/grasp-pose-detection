#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探测抓取数据集结构（只用标准库，Windows/WSL 都能跑）。

用法：
  python scripts/inspect_data.py                 # 默认扫 data/raw
  python scripts/inspect_data.py <数据集目录>

输出：目录层级、文件后缀分布、样例文件名、标注文件前几行、深度图尺寸。
目的是先看清真实格式再写解析，不靠猜。
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".d", ".csv", ".json", ".dat"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
DEPTH_SUFFIXES = {".tiff", ".tif", ".png", ".npy", ".exr"}


def png_size(p: Path):
    """读 PNG/JPEG 尺寸，不装 pillow。"""
    try:
        data = p.read_bytes()[:32]
    except OSError:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        import struct
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    return None


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    if not root.exists():
        print("[fail] 目录不存在: %s" % root)
        return 2

    files = [f for f in root.rglob("*") if f.is_file() and not f.name.startswith(".")]
    print("总文件数: %d" % len(files))
    if not files:
        print("[warn] 空目录：先把数据集放进 %s" % root)
        return 3

    suffix = Counter(f.suffix.lower() for f in files)
    print("\n后缀分布:")
    for s, n in suffix.most_common(12):
        print("  %-8s %d" % (s or "(无后缀)", n))

    dirs = sorted({f.parent for f in files})
    print("\n目录数: %d，前 15 个:" % len(dirs))
    for d in dirs[:15]:
        print("  %s" % d.relative_to(root))

    counter = Counter(f.name.rsplit("_", 1)[-1] for f in files)
    print("\n文件名尾段分布（前 10，能看出命名规则）:")
    for k, n in counter.most_common(10):
        print("  %-24s %d" % (k, n))

    print("\n样例文件（前 8）:")
    for f in files[:8]:
        print("  %s  (%d bytes)" % (f.relative_to(root), f.stat().st_size))

    imgs = [f for f in files if f.suffix.lower() in IMAGE_SUFFIXES]
    print("\n图像 %d 张；尺寸样例:" % len(imgs))
    shown = 0
    for f in imgs:
        if shown >= 4:
            break
        sz = png_size(f)
        print("  %-60s %s" % (f.relative_to(root), sz if sz else "非 PNG 或读不到"))
        shown += 1

    texts = [f for f in files if f.suffix.lower() in TEXT_SUFFIXES]
    print("\n标注类文本 %d 个；前 3 个的前 5 行:" % len(texts))
    for f in texts[:3]:
        print("\n  ---- %s ----" % f.relative_to(root))
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            print("    读取失败: %s" % e)
            continue
        print("    行数: %d" % len(lines))
        for line in lines[:5]:
            print("    %s" % line.strip())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
