# -*- coding: utf-8 -*-
"""相机几何：像素 + 深度 -> 相机坐标 -> 机器人基座坐标。

真机部署时，camera 内参应来自棋盘格标定，extrinsics 应来自手眼标定
（eye-in-hand 与 eye-to-hand 两种安装方式的外参含义不同，不能混用）。
"""
from __future__ import annotations

import numpy as np


def pixel_to_camera(u: float, v: float, depth: float, cam: dict) -> np.ndarray:
    """针孔模型反投影：像素 (u,v) + 深度 -> 相机坐标系下的 3D 点。

    u 为列（x，向右），v 为行（y，向下），与图像坐标一致。
    depth 会乘 depth_scale 换算成米。
    """
    fx = float(cam["fx"])
    fy = float(cam["fy"])
    cx = float(cam["cx"])
    cy = float(cam["cy"])
    z = float(depth) * float(cam.get("depth_scale", 1.0))
    if z <= 0:
        raise ValueError("深度非正，无法反投影（无效深度像素）")
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def camera_to_base(p_cam: np.ndarray, extrinsics: dict) -> np.ndarray:
    """相机坐标 -> 机器人基座坐标（4x4 齐次变换）。"""
    T = np.asarray(extrinsics["base_from_camera"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("base_from_camera 必须是 4x4，实际 %s" % (T.shape,))
    p_h = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64)
    return (T @ p_h)[:3]


def grasp_to_base_pose(u: float, v: float, depth: float, theta_img_deg: float,
                       width_px: float, cam: dict, extrinsics: dict) -> dict:
    """把一个像素级抓取候选换算成基座坐标系下的抓取位姿。

    返回字段：
      position_m   : 基座坐标下的抓取点 (x, y, z)
      yaw_deg      : 绕竖直轴（Z）的转角；相机与基座同姿态时等于图像角度
      width_m      : 张开宽度（按像素->米的比例近似，真机应由深度换算）
      depth_valid  : 深度是否有效
      metric_trustworthy : 米制尺寸是否可信。内参未经标定时为 False，
                     此时 width_m 只是量级参考，不能当作物理尺寸报出去。
    """
    p_cam = pixel_to_camera(u, v, depth, cam)
    p_base = camera_to_base(p_cam, extrinsics)
    return {
        "position_m": [float(x) for x in p_base],
        "yaw_deg": float(theta_img_deg),
        "width_m": float(width_px) * float(depth) * float(cam.get("depth_scale", 1.0)) / float(cam["fx"]),
        "depth_valid": True,
        "metric_trustworthy": bool(cam.get("calibrated", False)),
    }


def rotation_z(yaw_deg: float) -> np.ndarray:
    """绕 Z 轴旋转矩阵（3x3），用于把抓取姿态转成机器人末端姿态。"""
    t = np.deg2rad(yaw_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
