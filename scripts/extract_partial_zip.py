# -*- coding: utf-8 -*-
"""从（可能不完整的）zip 里解出完整条目。

下载中断时 central directory 缺失，常规解压工具会整体失败；
但 local header 是按顺序写在开头的，逐条解析就能救出已经下载完整的文件。
"""
from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path


def scan(data: bytes):
    total = len(data)
    off = 0
    files = []
    while True:
        off = data.find(b"PK\x03\x04", off)
        if off < 0 or off + 30 > total:
            break
        (ver, flag, method, mt, md, crc, csize, usize, nlen, elen) = struct.unpack(
            "<HHHHHIIIHH", data[off + 4:off + 30])
        name = data[off + 30:off + 30 + nlen].decode("utf-8", "replace")
        body_start = off + 30 + nlen + elen
        end = body_start + csize
        files.append({"name": name, "method": method, "csize": csize,
                      "body": body_start, "end": end, "complete": end <= total})
        off = end
    return files


def main() -> int:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/Jacquard_Samples.zip")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/raw")
    data = src.read_bytes()
    files = scan(data)
    done = 0
    for f in files:
        if not f["complete"]:
            continue
        target = out / f["name"]
        if f["name"].endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
            continue
        payload = data[f["body"]:f["end"]]
        if f["method"] == 8:
            try:
                payload = zlib.decompress(payload, -15)
            except zlib.error as e:
                print("[skip] %s 解压失败: %s" % (f["name"], e))
                continue
        elif f["method"] != 0:
            print("[skip] %s 压缩方法 %d 不支持" % (f["name"], f["method"]))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        done += 1
    print("解出 %d 个文件（共 %d 条目）-> %s" % (done, len(files), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
