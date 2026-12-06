# -*- coding: utf-8 -*-
"""验证翻转 / 缩放的几何正确性：标量公式 vs 真实实现。

思路：用「把标注按几何变换后再栅格化」得到参照，
再和 src/data/augment.py 里对已栅格图做变换的输出比对。
两边一致，说明增强实现没有把位置/朝向/宽度弄错。

旋转的验证见 outputs/verify_rotate_aug.py（角度误差 0，已通过）。

判定口径沿用旋转那份：角度通道与宽度通道误差必须≈0；
像素集合允许边界舍入差异（轴对齐矩形压在整数像素上必然差一列），
所以看 IoU + 质心偏差，而不是逐像素 maxerr。
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augment import hflip, vflip, zoom  # noqa: E402
from src.data.jacquard import Grasp, grasps_to_maps  # noqa: E402

H = W = 300
WIDTH_MAX_PX = 150.0

GRASPS = [
    Grasp(150.0, 150.0, 0.0, 60.0, 20.0),
    Grasp(80.0, 200.0, 37.0, 40.0, 18.0),
    Grasp(220.0, 90.0, -55.0, 100.0, 25.0),
    Grasp(60.0, 40.0, 90.0, 30.0, 12.0),
    Grasp(180.0, 120.0, 5.0, 120.0, 30.0),   # 贴 0/180 边界，专门测符号翻转
]


def maps_of(g: Grasp) -> dict:
    m = grasps_to_maps([g], H, W)
    m["width"] = np.clip(m["width"] / WIDTH_MAX_PX, 0.0, 1.0)
    return m


def to_tensor(m: dict):
    target = torch.from_numpy(np.stack(
        [m["quality"], m["sin2"], m["cos2"], m["width"]], axis=0)).float()
    mask = (target[0] > 0.5).float()
    depth = torch.zeros(1, H, W)
    return depth, target, mask


def hflip_grasp(g: Grasp) -> Grasp:
    return Grasp((W - 1) - g.x, g.y, 180.0 - g.theta, g.opening, g.jaws)


def vflip_grasp(g: Grasp) -> Grasp:
    return Grasp(g.x, (H - 1) - g.y, -g.theta, g.opening, g.jaws)


def zoom_grasp(g: Grasp, s: float) -> Grasp:
    return Grasp((g.x - W / 2.0) * s + W / 2.0,
                 (g.y - H / 2.0) * s + H / 2.0,
                 g.theta, g.opening * s, g.jaws * s)


def _erode(mask: np.ndarray, it: int = 2) -> np.ndarray:
    m = mask.copy()
    for _ in range(it):
        m = (m & np.roll(m, 1, 0) & np.roll(m, -1, 0)
             & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    return m


def compare(name: str, ref_t, got_m, w_factor: float) -> bool:
    """只比矩形内部（腐蚀掉 2px 边界）。

    缩放用的是双线性插值，斜边附近的过渡像素必然介于两个值之间，
    那是插值的正常行为，不是几何错。拿它做 maxerr 会误报全错——
    这一点和旋转验证里「轴对齐边界差一列」是同一类坑。
    """
    ref = {k: v.numpy() for k, v in zip(("quality", "sin2", "cos2", "width"), ref_t)}
    a = ref["quality"] > 0.5
    b = got_m["quality"] > 0.5
    inter = int((a & b).sum())
    union = int((a | b).sum())
    iou = inter / union if union else 0.0

    ca = np.argwhere(a).mean(axis=0) if a.any() else np.array([0, 0])
    cb = np.argwhere(b).mean(axis=0) if b.any() else np.array([0, 0])
    cen = float(np.linalg.norm(ca - cb))

    core = _erode(a, 2) & _erode(b, 2)
    ang_err = 0.0
    w_err = 0.0
    if core.any():
        ys, xs = np.where(core)
        ang_err = max(
            float(np.abs(ref["sin2"][ys, xs] - got_m["sin2"][ys, xs]).max()),
            float(np.abs(ref["cos2"][ys, xs] - got_m["cos2"][ys, xs]).max()),
        )
        w_err = float(np.abs(ref["width"][ys, xs] * w_factor - got_m["width"][ys, xs]).max())

    good = (ang_err < 1e-2) and (w_err < 2e-2) and (iou > 0.80) and (cen < 2.0)
    print("%-18s IoU=%.4f 质心差=%.2fpx 角度err=%.4f 宽度err=%.4f %s"
          % (name, iou, cen, ang_err, w_err, "OK" if good else "BAD"))
    return good


def main() -> int:
    ok_all = True
    for gi, g in enumerate(GRASPS):
        base = maps_of(g)
        dt, target, mask = to_tensor(base)

        # 1) 水平翻转
        ref_t = hflip(dt, target, mask)[1]
        ok_all &= compare("g%d hflip t=%g" % (gi, g.theta), ref_t, maps_of(hflip_grasp(g)), 1.0)

        # 2) 垂直翻转
        ref_t = vflip(dt, target, mask)[1]
        ok_all &= compare("g%d vflip t=%g" % (gi, g.theta), ref_t, maps_of(vflip_grasp(g)), 1.0)

        # 3) 缩放（augment 里 width 已乘 s，标注侧也乘 s，所以 w_factor=1）
        for s in (0.8, 1.25):
            ref_t = zoom(dt, target, mask, s)[1]
            ok_all &= compare("g%d zoom %.2f" % (gi, s), ref_t, maps_of(zoom_grasp(g, s)), 1.0)

    print("\n翻转/缩放几何验证:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
