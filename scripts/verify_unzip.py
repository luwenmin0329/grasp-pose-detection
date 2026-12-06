#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""校验并解压 Jacquard 完整包。

先 testzip 检查 CRC，再打印包内结构，最后解压到 data/raw。
"""
from __future__ import annotations

import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    zpath = ROOT / "data" / "raw" / "Jacquard_Samples_full.zip"
    dest = ROOT / "data" / "raw"

    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        if bad:
            print("[fail] CRC 校验失败: %s" % bad)
            return 3
        print("[ok] CRC 校验通过（%d 个条目）" % len(z.namelist()))

        names = [n for n in z.namelist() if not n.endswith("/")]
        tops = Counter(n.split("/")[0] for n in names)
        print("顶层目录: %s" % dict(tops))

        exts = Counter(Path(n).suffix.lower() for n in names)
        print("文件类型: %s" % dict(exts))

        objs = sorted({n.split("/")[1] for n in names if len(n.split("/")) > 2})
        print("物体数: %d" % len(objs))
        for o in objs:
            files = [n for n in names if n.split("/")[1] == o]
            scenes = {Path(f).name.split("_")[0] for f in files}
            print("  %s  场景 %d  文件 %d" % (o[:12], len(scenes), len(files)))

        z.extractall(dest)
        print("[ok] 已解压到 %s" % dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
