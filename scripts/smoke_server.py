# -*- coding: utf-8 -*-
"""服务端烟测：起 uvicorn -> 调 /health /scenes /detect /feedback /stats -> 关掉。

用法（项目根目录）：
  python scripts/smoke_server.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8123


def _get(url: str):
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, payload: dict):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    env = {"PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.deploy.server:app",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), env={**dict(__import__("os").environ), **env},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    base = "http://127.0.0.1:%d" % PORT
    try:
        for _ in range(40):
            time.sleep(0.5)
            try:
                health = _get(base + "/health")
                break
            except Exception:
                continue
        else:
            print("[fail] 服务 20 秒内没起来")
            print(proc.stderr.read().decode("utf-8", "replace")[-2000:])
            return 2

        print("[health] %s" % health)

        scenes = _get(base + "/scenes?limit=3")
        print("[scenes] total=%d items=%s" % (scenes["total"], scenes["items"]))
        if not scenes["items"]:
            print("[fail] 没有场景，先解压数据")
            return 2

        scene_id = scenes["items"][0]
        det = _post(base + "/detect", {"scene_id": scene_id, "topk": 3})
        print("[detect] scene=%s 标注=%d 候选=%d 有效位姿=%d 耗时=%.1fms"
              % (det["scene_id"], det["n_annotation"], det["n_candidates"],
                 det["n_valid_pose"], det["elapsed_ms"]))
        for p in det["poses"]:
            print("   像素(%s) 基座(x=%.3f y=%.3f z=%.3f) yaw=%.1f° 宽=%.4fm"
                  % (p["px"], p["position_m"][0], p["position_m"][1],
                     p["position_m"][2], p["yaw_deg"], p["width_m"]))

        fb = _post(base + "/feedback", {"cmd_id": "test1", "grasp_id": "g1",
                                       "success": True, "latency_s": 2.1})
        print("[feedback] %s" % fb)
        print("[stats] %s" % _get(base + "/stats"))

        print("[ok] 服务端链路验证通过")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
