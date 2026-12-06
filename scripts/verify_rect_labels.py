#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目检 GraspNet 官方 rect 标注：列义、角度单位、旋转方向。

为什么必须先跑这个：rect_labels.zip 的 npy 在资料里有三种可能的出入 ——
  ① 列是不是 (x, y, theta, width, height)，后面有没有多带 object_id / score；
  ② theta 是弧度还是角度；
  ③ theta 的旋转方向（图像坐标 y 轴朝下，逆时针 vs 顺时针会差一个负号）。
任一处猜错，sin2θ/cos2θ 通道就是错的，训出来的角度会跟随机一样，而且不会报错。
所以这里把同一帧按三种约定各画一遍并排输出，肉眼确认哪一种框贴合物体。

用法：
  # 抽 3 帧 × 双相机，全部场景里第一个
  python scripts/verify_rect_labels.py --root data/raw/graspnet

  # 指定场景与帧
  python scripts/verify_rect_labels.py --root data/raw/graspnet --scene scene_0090 --frames 0,64,128

  # 只画 kinect
  python scripts/verify_rect_labels.py --root data/raw/graspnet --cam kinect --num 2
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.graspnet import read_camk, read_depth_m, read_rect  # noqa: E402

PANELS = (
    ("A rad +theta", "rad", +1),
    ("B deg +theta", "deg", +1),
    ("C rad -theta", "rad", -1),
)


def _imread(path, flags=None):
    """中文路径安全读图：cv2.imread 在 Windows 上遇到非 ASCII 路径会直接返回 None。"""
    import cv2
    import numpy as np

    flags = cv2.IMREAD_COLOR if flags is None else flags
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def _imwrite(path, img) -> bool:
    """中文路径安全写图。"""
    import cv2
    import numpy as np

    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _corners(x: float, y: float, w: float, h: float, theta_rad: float) -> np.ndarray:
    """以 (x,y) 为中心、width 沿 theta 方向、height 垂直方向的矩形四角。"""
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    hw, hh = w / 2.0, h / 2.0
    dxw, dyw = hw * ct, hw * st
    dxh, dyh = -hh * st, hh * ct
    return np.array([
        [x - dxw - dxh, y - dyw - dyh],
        [x + dxw - dxh, y + dyw - dyh],
        [x + dxw + dxh, y + dyw + dyh],
        [x - dxw + dxh, y - dyw + dyh],
    ], np.int32)


def _draw_panel(img, rects, unit: str, sign: int, label: str, text_scale: float, swap: bool = False):
    import cv2

    canvas = img.copy()
    for row in rects:
        x, y, ang, w, h = (float(v) for v in row[:5])
        if swap:
            w, h = h, w
        theta = ang if unit == "rad" else math.radians(ang)
        theta = theta * sign
        if w <= 0:
            continue
        hh = h if h > 0 else max(w * 0.3, 4.0)
        pts = _corners(x, y, w, hh, theta)
        cv2.polylines(canvas, [pts], True, (60, 200, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (int(x), int(y)), 3, (80, 80, 255), -1)

    bar = int(34 * max(1.0, canvas.shape[0] / 720.0))
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar), (0, 0, 0), -1)
    cv2.putText(canvas, "%s  n=%d" % (label, len(rects)), (10, int(bar * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.5, text_scale), (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _load_rgb(cdir: Path, frame: str):
    p = cdir / "rgb" / (frame + ".png")
    return _imread(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/graspnet")
    ap.add_argument("--out", default="outputs/rect_check")
    ap.add_argument("--scene", default="")
    ap.add_argument("--cam", default="both", choices=("both", "kinect", "realsense"))
    ap.add_argument("--frames", default="", help="逗号分隔的帧号，如 0,64,128")
    ap.add_argument("--num", type=int, default=3, help="未指定 --frames 时每场景均匀抽几帧")
    ap.add_argument("--max-rects", type=int, default=120, help="每帧最多画多少条（太多会糊）")
    ap.add_argument("--swap-wh", action="store_true",
                    help="把第 4/5 列当成（指长, 开口）来画：用来看「语义是不是反了」")
    args = ap.parse_args()

    import cv2

    root = Path(args.root)
    scenes_dir = root / "scenes" if (root / "scenes").is_dir() else root
    scene_dirs = sorted([d for d in scenes_dir.iterdir() if d.is_dir() and d.name.startswith("scene_")])
    if not scene_dirs:
        print("[fail] %s 下没有 scene_* 目录" % scenes_dir)
        return 2
    if args.scene:
        scene_dirs = [d for d in scene_dirs if d.name == args.scene]
        if not scene_dirs:
            print("[fail] 找不到场景 %s" % args.scene)
            return 2

    cams = ["kinect", "realsense"] if args.cam == "both" else [args.cam]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_img = 0
    for sd in scene_dirs[:1]:
        for cam in cams:
            cdir = sd / cam
            if not cdir.is_dir():
                continue
            frame_names = sorted(p.stem for p in (cdir / "rect").glob("*.npy")) if (cdir / "rect").is_dir() else []
            if not frame_names:
                print("[skip] %s/%s 没有 rect/ 目录（rect_labels 还没合并进来？）" % (sd.name, cam))
                continue

            if args.frames:
                picked = [f.zfill(4) for f in args.frames.split(",")]
            else:
                idx = np.linspace(0, len(frame_names) - 1, min(args.num, len(frame_names))).round().astype(int)
                picked = [frame_names[i] for i in sorted(set(idx.tolist()))]

            for fr in picked:
                rgb = _load_rgb(cdir, fr)
                if rgb is None:
                    print("[skip] %s/%s/%s 没有 rgb" % (sd.name, cam, fr))
                    continue
                rects = read_rect(cdir, fr)
                try:
                    depth = read_depth_m(cdir, fr)
                    depth_shape = depth.shape
                except Exception as e:
                    depth_shape = "(读失败: %s)" % type(e).__name__
                try:
                    camk = read_camk(cdir)
                except Exception:
                    camk = None

                print("\n== %s / %s / frame %s" % (sd.name, cam, fr))
                print("   rect 条数 %d｜列数 5（已截断）｜depth %s" % (len(rects), depth_shape))
                if camk is not None:
                    print("   camK fx=%.1f fy=%.1f cx=%.1f cy=%.1f" % (camk[0, 0], camk[1, 1], camk[0, 2], camk[1, 2]))
                if len(rects) == 0:
                    print("   [warn] 该帧没有标注，换一帧再看")
                    continue

                ang_absmax = float(np.abs(rects[:, 2]).max())
                wmin, wmean, wmax = float(rects[:, 3].min()), float(rects[:, 3].mean()), float(rects[:, 3].max())
                hcol = rects[:, 4]
                print("   theta |max|=%.3f -> %s" % (ang_absmax, "弧度" if ang_absmax <= 2 * math.pi + 0.5 else "角度"))
                print("   width  min/mean/max = %.1f / %.1f / %.1f 像素" % (wmin, wmean, wmax))
                print("   第5列 min/mean/max = %.2f / %.2f / %.2f" % (float(hcol.min()), float(hcol.mean()), float(hcol.max())))

                # 只画前 max_rects 条，避免标注太密看不清
                sub = rects[:args.max_rects]
                text_scale = max(0.45, rgb.shape[1] / 1600.0)
                panels = [_draw_panel(rgb, sub, unit, sign, label, text_scale, args.swap_wh)
                          for label, unit, sign in PANELS]
                gaps = [np.zeros((rgb.shape[0], 8, 3), np.uint8)] * 0
                row = np.hstack([panels[0], np.full((rgb.shape[0], 6, 3), 255, np.uint8),
                                 panels[1], np.full((rgb.shape[0], 6, 3), 255, np.uint8), panels[2]])
                name = "%s_%s_%s.png" % (sd.name, cam, fr)
                _imwrite(out_dir / name, row)
                print("   -> %s" % (out_dir / name))
                n_img += 1

    print("\n共写出 %d 张对比图到 %s" % (n_img, out_dir))
    print("判读方法：看哪一种颜色的框把物体/料箱里的零件「卡住」——长边贴住可抓的两侧、短边是夹爪张开的跨度。")
    print("三者都歪说明列义不是 (x,y,theta,w,h)，回到 npy 里逐列打印确认。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
