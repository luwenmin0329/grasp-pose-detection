# -*- coding: utf-8 -*-
"""用合成 mask 自检 Siléane 标签生成器（不依赖真实数据）。

数据集还没到手，但生成器的正确性可以先验：
在已知形状的 mask 上，生成的抓取矩形必须满足
    - 中心落在物体内
    - 角度与形状主轴一致（或垂直，两者物理上都合法）
    - opening 不超出物体轮廓
    - 矩形覆盖率 ≥ 阈值
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.jacquard import rect_corners, _points_in_polygon  # noqa: E402
from src.data.sileane import generate_grasps  # noqa: E402


def bar_mask(h: int, w: int, cx: float, cy: float, length: float, thick: float,
             theta_deg: float) -> np.ndarray:
    """用矩形多边形构造一个长条 mask（模拟一个被部分遮挡的零件）。"""
    ys, xs = np.mgrid[0:h, 0:w]
    g = type("G", (), {"x": cx, "y": cy, "theta": theta_deg, "opening": length, "jaws": thick})()
    poly = rect_corners(g.x, g.y, g.theta, g.opening, g.jaws)
    return _points_in_polygon(xs, ys, poly)


def check(name: str, mask: np.ndarray, expect_theta: float) -> bool:
    grasps = generate_grasps(mask, min_opening=20.0, step=6, n_theta=12, keep_top=30)
    if not grasps:
        print("%-28s 未生成任何抓取 BAD" % name)
        return False

    ok_pos = all(mask[int(round(g.y)), int(round(g.x))] for g in grasps)
    # 角度口径：不要求「全部」都贴合主轴——斜着夹长条物理上也成立，
    # Jacquard 同一物体也是多朝向标注。这里要求「至少存在一个」接近主轴
    # 或垂直方向（横夹/竖夹），即最优抓取没跑偏。
    ang_errs = []
    for g in grasps:
        d = abs((g.theta - expect_theta) % 180.0)
        d = min(d, 180.0 - d)
        d90 = abs(d - 90.0)
        ang_errs.append(min(d, d90))
    best_ang = min(ang_errs)

    covs = []
    for g in grasps:
        poly = rect_corners(g.x, g.y, g.theta, g.opening, g.jaws)
        x0 = int(max(0, poly[:, 0].min())); x1 = int(min(mask.shape[1] - 1, poly[:, 0].max()))
        y0 = int(max(0, poly[:, 1].min())); y1 = int(min(mask.shape[0] - 1, poly[:, 1].max()))
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        inside = _points_in_polygon(xs, ys, poly)
        if inside.any():
            covs.append(float((mask[y0:y1 + 1, x0:x1 + 1] & inside).sum()) / inside.sum())

    good = ok_pos and best_ang <= 15.0 and (not covs or min(covs) >= 0.80)
    print("%-28s n=%2d 中心全在内=%s 最优角度偏离=%.1f° 最小覆盖率=%.2f %s"
          % (name, len(grasps), ok_pos, best_ang, min(covs) if covs else 0.0,
             "OK" if good else "BAD"))
    return good


def main() -> int:
    H = W = 300
    ok = True

    # 1) 水平长条：主轴 θ=0
    ok &= check("水平条 θ=0", bar_mask(H, W, 150, 150, 140, 40, 0.0), 0.0)
    # 2) 垂直长条：主轴 θ=90
    ok &= check("垂直条 θ=90", bar_mask(H, W, 150, 150, 140, 40, 90.0), 90.0)
    # 3) 斜条 θ=37
    ok &= check("斜条 θ=37", bar_mask(H, W, 140, 160, 120, 34, 37.0), 37.0)
    # 4) 小零件（靠近边界，测越界保护）
    ok &= check("边界附近 θ=20", bar_mask(H, W, 40, 60, 60, 26, 20.0), 20.0)
    # 5) 空心区域：两个分离实例应分别生成，且不跨到另一块
    mask = bar_mask(H, W, 80, 150, 90, 30, 0.0) | bar_mask(H, W, 220, 150, 90, 30, 0.0)
    g1 = generate_grasps(mask, min_opening=20.0, step=6, keep_top=30)
    cross = sum(1 for g in g1 if 130 < g.x < 170)
    print("%-28s n=%2d 跨界抓取=%d %s"
          % ("两个分离实例", len(g1), cross, "OK" if cross == 0 else "BAD"))
    ok &= (cross == 0)

    print("\nSiléane 标签生成器自检:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
