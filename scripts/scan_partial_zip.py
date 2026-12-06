# -*- coding: utf-8 -*-
"""扫描（可能不完整的）zip：按 local header 顺序列出条目及是否完整。

用于数据集下载只到一半时，判断能否先解出几个完整场景跑通链路。
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path


def scan(path: Path):
    data = path.read_bytes()
    total = len(data)
    off = 0
    files = []
    while True:
        off = data.find(b"PK\x03\x04", off)
        if off < 0 or off + 30 > total:
            break
        try:
            (ver, flag, method, mt, md, crc, csize, usize, nlen, elen) = struct.unpack(
                "<HHHHHIIIHH", data[off + 4:off + 30])
        except struct.error:
            break
        name = data[off + 30:off + 30 + nlen].decode("utf-8", "replace")
        end = off + 30 + nlen + elen + csize
        files.append({"name": name, "method": method, "csize": csize,
                      "usize": usize, "start": off, "end": end, "complete": end <= total})
        off = end
    return files, total


def main() -> int:
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/Jacquard_Samples.zip")
    if not p.exists():
        print("文件不存在: %s" % p)
        return 2
    files, total = scan(p)
    ok = [f for f in files if f["complete"]]
    print("字节数: %d（%d 条目，其中完整 %d 条）" % (total, len(files), len(ok)))
    for f in files[:40]:
        print("  [%s] %s  csize=%d usize=%d" % ("OK" if f["complete"] else "--", f["name"], f["csize"], f["usize"]))
    if len(files) > 40:
        print("  ... 共 %d 条" % len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
