# -*- coding: utf-8 -*-
"""闭环协议：检测结果 -> 抓取指令 -> 执行反馈。

消息字段刻意做得扁平，方便后续换成真实机器人厂家的 TCP/JSON 协议，
或映射到 Modbus/OPC-UA 的寄存器布局。
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class GraspCommand:
    grasp_id: str
    scene_id: str
    position_m: list          # 基座坐标系 (x, y, z)
    yaw_deg: float
    width_m: float
    score: float
    approach_height_m: float
    created_at: float = field(default_factory=time.time)
    cmd_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    note: str = ""


@dataclass
class ExecutionResult:
    cmd_id: str
    grasp_id: str
    success: bool
    latency_s: float
    failure_reason: str = ""
    executed_at: float = field(default_factory=time.time)
    simulated: bool = True     # 没有真机时为 True，真机接入后置 False


def command_to_json(cmd: GraspCommand) -> str:
    return json.dumps(asdict(cmd), ensure_ascii=False)


def result_to_json(res: ExecutionResult) -> str:
    return json.dumps(asdict(res), ensure_ascii=False)
