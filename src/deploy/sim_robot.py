# -*- coding: utf-8 -*-
"""模拟机器人执行器（无真机时用于验证闭环链路）。

重要：这里的成功率与耗时都是按配置模拟出来的，不是实测指标。
任何对外材料引用这些数字，必须注明"模拟执行器"。
"""
from __future__ import annotations

import random
import time

from src.deploy.protocol import ExecutionResult, GraspCommand


class SimRobot:
    def __init__(self, cfg: dict):
        rcfg = cfg.get("robot", {}) or {}
        self.approach_h = float(rcfg.get("approach_height_m", 0.10))
        self.speed = float(rcfg.get("travel_speed_m_s", 0.15))
        self.close_t = float(rcfg.get("gripper_close_time_s", 0.35))
        self.lift_h = float(rcfg.get("lift_height_m", 0.08))
        self.success_rate = float(rcfg.get("success_rate", 0.85))
        self.rng = random.Random(int(rcfg.get("seed", 7)))

    def plan_cycle_time(self, cmd: GraspCommand) -> float:
        """按运动学粗略估算一个抓放节拍（秒）。

        注意：position_m[2] 是物体相对基座的高度，不是每次运动要走的路程。
        真实节拍只取决于「悬停高度 -> 抓取点 -> 抬起」这段行程，
        所以这里用 approach_h / lift_h，不用 z；否则深度大的场景会算出
        几十秒的假节拍。
        """
        approach = self.approach_h / self.speed      # 移动到抓取点上方
        descend = self.approach_h / self.speed       # 从悬停高度下降到抓取点
        lift = self.lift_h / self.speed              # 夹紧后抬起
        return approach + descend + self.close_t + lift

    def execute(self, cmd: GraspCommand) -> ExecutionResult:
        ideal = self.plan_cycle_time(cmd)
        # 在理想节拍上叠加 ±10% 抖动，模拟真实通信与执行误差
        latency = ideal * self.rng.uniform(0.9, 1.1)
        time.sleep(0.0)  # 不真的等，只返回估算值；真机接入后改成阻塞等待
        ok = self.rng.random() < self.success_rate
        reason = "" if ok else "模拟失败：抓取点偏移或夹持打滑"
        return ExecutionResult(
            cmd_id=cmd.cmd_id,
            grasp_id=cmd.grasp_id,
            success=ok,
            latency_s=round(latency, 3),
            failure_reason=reason,
            simulated=True,
        )


class DryRunRobot(SimRobot):
    """确定性执行器：永远成功、耗时等于理想节拍，适合做回归测试。"""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.success_rate = 1.0

    def execute(self, cmd: GraspCommand) -> ExecutionResult:
        ideal = self.plan_cycle_time(cmd)
        return ExecutionResult(
            cmd_id=cmd.cmd_id,
            grasp_id=cmd.grasp_id,
            success=True,
            latency_s=round(ideal, 3),
            simulated=True,
        )
