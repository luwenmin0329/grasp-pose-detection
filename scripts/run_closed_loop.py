#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""商业闭环串跑：深度图 -> 抓取候选 -> 基座坐标 -> 下发指令 -> 执行反馈 -> 日志。

用法（项目根目录）：
  python scripts/run_closed_loop.py                  # 第一个场景
  python scripts/run_closed_loop.py --scenes 5       # 连续跑 5 个场景
  python scripts/run_closed_loop.py --dry-run        # 确定性执行器（永远成功）

说明：执行端为模拟器，成功率与节拍是配置模拟值，不是实测指标。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.jacquard import list_scenes, parse_grasps, read_depth  # noqa: E402
from src.deploy.protocol import GraspCommand, result_to_json        # noqa: E402
from src.deploy.sim_robot import DryRunRobot, SimRobot              # noqa: E402
from src.geometry.calibration import grasp_to_base_pose            # noqa: E402
from src.infer.predictor import build_detector                     # noqa: E402


def _load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _patch_depth(depth, x: int, y: int, radius: int = 2) -> float:
    """取候选点邻域的中值深度，无效像素（<=0 或 NaN）不参与。"""
    if depth is None:
        return float("nan")
    h, w = depth.shape[:2]
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    patch = depth[y0:y1, x0:x1].astype(np.float64)
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size == 0:
        return float("nan")
    return float(np.median(patch))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--per-scene", type=int, default=1, help="每个场景下发几个抓取指令")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default="outputs/logs")
    args = ap.parse_args()

    cfg = _load_cfg(args.config)
    cam = cfg.get("camera", {}) or {}
    ext = cfg.get("extrinsics", {}) or {}
    robot = (DryRunRobot(cfg) if args.dry_run else SimRobot(cfg))
    detector = build_detector(cfg)

    scenes = list_scenes(args.root)
    if not scenes:
        print("[fail] 没找到场景，先解压数据集到 %s" % args.root)
        return 2

    picked = scenes[args.start:args.start + args.scenes]
    print("闭环开始：%d 个场景，执行器=%s，每个场景下发 %d 个"
          % (len(picked), type(robot).__name__, args.per_scene))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ("closed_loop_%s.jsonl" % time.strftime("%Y%m%d_%H%M%S"))
    log_f = log_path.open("w", encoding="utf-8")

    total_cands = total_cmds = total_ok = 0
    t_detect_all = 0.0
    t_exec_all = 0.0
    depth_scale_reported = False

    for s in picked:
        print("\n[scene] %s" % s["id"])

        # 1) 深度
        depth = read_depth(s["depth"]) if s["depth"] else None
        if depth is not None and not depth_scale_reported and depth.size:
            finite = depth[np.isfinite(depth) & (depth > 0)]
            if finite.size:
                print("[depth] 有效像素 %d，min=%.4f p50=%.4f p99=%.4f max=%.4f"
                      % (finite.size, finite.min(), np.median(finite),
                         np.percentile(finite, 99), finite.max()))
                if str(cam.get("depth_unit", "unknown")) == "unknown":
                    print("[depth] 单位未确认，反投影结果仅供链路验证")
                else:
                    print("[depth] 单位=%s（配置声明），depth_scale=%s"
                          % (cam.get("depth_unit"), cam.get("depth_scale", 1.0)))
            else:
                print("[depth] 全部像素无效")
            depth_scale_reported = True

        # 2) 检测（backend=onnx 走 GG-CNN 真推理，gt 则用标注代理）
        t0 = time.perf_counter()
        grasps = parse_grasps(s["grasps"])
        cands = detector.detect(depth, grasps)
        t_detect = time.perf_counter() - t0
        t_detect_all += t_detect
        total_cands += len(cands)
        print("[detect] backend=%s 标注 %d 条 -> 候选 %d 个（耗时 %.1f ms）"
              % (detector.name, len(grasps), len(cands), t_detect * 1000))

        if not cands:
            print("[warn] 该场景无可用候选，跳过")
            continue

        # 3) 候选 -> 基座坐标
        poses = []
        for c in cands:
            u, v = int(round(c["x"]), ), int(round(c["y"]))
            z = _patch_depth(depth, u, v)
            if not np.isfinite(z) or z <= 0:
                print("[warn] 候选 (%.1f, %.1f) 深度无效，跳过" % (c["x"], c["y"]))
                continue
            pose = grasp_to_base_pose(c["x"], c["y"], z, c["theta"], c["width"], cam, ext)
            pose.update({"score": c["score"], "px": [c["x"], c["y"]], "z_raw": z})
            poses.append(pose)

        poses.sort(key=lambda p: -p["score"])
        if not poses:
            print("[warn] 所有候选深度都无效，跳过该场景（深度单位/数据可能有问题）")
            continue

        best = poses[0]
        print("[pose] 最优抓取：像素(%s) 基座坐标(x=%.4f y=%.4f z=%.4f) yaw=%.1f° 宽度=%.4f"
              % (best["px"], best["position_m"][0], best["position_m"][1],
                 best["position_m"][2], best["yaw_deg"], best["width_m"]))

        # 4) 下发 + 5) 执行反馈
        for i, p in enumerate(poses[:args.per_scene]):
            cmd = GraspCommand(
                grasp_id="%s#%d" % (s["id"], i),
                scene_id=s["id"],
                position_m=p["position_m"],
                yaw_deg=p["yaw_deg"],
                width_m=p["width_m"],
                score=p["score"],
                approach_height_m=robot.approach_h,
                note="simulator" if not args.dry_run else "dry-run",
            )
            res = robot.execute(cmd)
            total_cmds += 1
            total_ok += int(res.success)
            t_exec_all += res.latency_s

            log_f.write(json.dumps({
                "scene": s["id"],
                "grasp_id": cmd.grasp_id,
                "cmd_id": cmd.cmd_id,
                "position_m": cmd.position_m,
                "yaw_deg": cmd.yaw_deg,
                "width_m": cmd.width_m,
                "score": cmd.score,
                "exec": json.loads(result_to_json(res)),
                "detect_ms": round(t_detect * 1000, 2),
            }, ensure_ascii=False) + "\n")
            print("[exec] %s success=%s 节拍=%.2fs simulated=%s"
                  % (cmd.grasp_id, res.success, res.latency_s, res.simulated))

    log_f.close()

    print("\n=== 闭环汇总（执行端为模拟器）===")
    print("场景数: %d" % len(picked))
    print("候选数: %d" % total_cands)
    print("下发指令: %d" % total_cmds)
    print("成功: %d（%.0f%%）" % (total_ok, 100.0 * total_ok / max(total_cmds, 1)))
    print("检测总耗时: %.1f ms" % (t_detect_all * 1000))
    print("执行节拍合计: %.2f s" % t_exec_all)
    print("日志: %s" % log_path)
    print("注：成功率与节拍来自模拟配置，不代表实测性能")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
