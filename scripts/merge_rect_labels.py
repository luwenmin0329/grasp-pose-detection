#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 rect_labels.zip 解压出来的 rect/ 目录合并进主数据目录。

rect_labels.zip 的结构是 scenes/scene_XXXX/{kinect,realsense}/rect/*.npy，
而 build_graspnet.py 期望的是 scenes/scene_XXXX/{kinect,realsense}/rect/ 与
depth/、rgb/ 并列。两边目录名一致，所以这里只做「按相机目录挂过去」这一件事。

用法：
  # 先看会做什么，不落盘
  python scripts/merge_rect_labels.py --src D:/Downloads/rect_labels --dst data/raw/graspnet --dry-run

  # 真的合并（默认复制；加 --link 用硬链接省磁盘，同盘才可行）
  python scripts/merge_rect_labels.py --src D:/Downloads/rect_labels --dst data/raw/graspnet

  # 只合并两个场景
  python scripts/merge_rect_labels.py --src ... --dst ... --scenes scene_0090,scene_0095
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _scene_root(src: Path) -> Path:
    """rect_labels 解压后可能是 src/scenes/scene_*，也可能直接 src/scene_*。"""
    if (src / "scenes").is_dir():
        return src / "scenes"
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="rect_labels 解压后的目录")
    ap.add_argument("--dst", required=True, help="主数据目录（含 scenes/ 的那一层）")
    ap.add_argument("--scenes", default="", help="逗号分隔，留空表示全部")
    ap.add_argument("--link", action="store_true", help="用硬链接代替复制")
    ap.add_argument("--overwrite", action="store_true", help="目标已存在时覆盖")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src_root = _scene_root(Path(args.src))
    dst_root = Path(args.dst)
    dst_scenes = dst_root / "scenes" if (dst_root / "scenes").is_dir() else dst_root

    if not src_root.is_dir():
        print("[fail] src 不存在: %s" % src_root)
        return 2
    if not dst_scenes.is_dir():
        print("[fail] dst 下没有 scenes/ 也没有 scene_*: %s" % dst_scenes)
        return 2

    only = {s.strip() for s in args.scenes.split(",") if s.strip()} if args.scenes else None
    n_copy = n_skip = 0
    for sd in sorted(src_root.glob("scene_*")):
        if only and sd.name not in only:
            continue
        for cam_dir in sorted(sd.glob("*")):
            rect_dir = cam_dir / "rect"
            if not rect_dir.is_dir():
                continue
            cam = cam_dir.name
            if cam not in ("kinect", "realsense"):
                continue
            target = dst_scenes / sd.name / cam / "rect"
            npys = sorted(rect_dir.glob("*.npy"))
            print("%s/%s: %d 个 npy -> %s" % (sd.name, cam, len(npys), target))
            if args.dry_run or not npys:
                continue
            target.mkdir(parents=True, exist_ok=True)
            for f in npys:
                dst_f = target / f.name
                if dst_f.exists() and not args.overwrite:
                    n_skip += 1
                    continue
                if args.link:
                    try:
                        if dst_f.exists():
                            dst_f.unlink()
                        dst_f.hardlink_to(f) if hasattr(dst_f, "hardlink_to") else _hardlink(f, dst_f)
                    except OSError:
                        shutil.copy2(f, dst_f)
                else:
                    shutil.copy2(f, dst_f)
                n_copy += 1

    print("\n%s：复制/链接 %d 个，跳过 %d 个" % ("[dry-run]" if args.dry_run else "[done]", n_copy, n_skip))
    if args.dry_run:
        print("确认无误后去掉 --dry-run 再跑一次。")
    return 0


def _hardlink(src: Path, dst: Path) -> None:
    import os

    os.link(str(src), str(dst))


if __name__ == "__main__":
    raise SystemExit(main())
