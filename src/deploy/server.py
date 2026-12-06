# -*- coding: utf-8 -*-
"""抓取检测服务（FastAPI）：/detect 出抓取位姿，/feedback 收执行结果。

启动：
  uvicorn src.deploy.server:app --host 0.0.0.0 --port 8000
或：
  python src/deploy/server.py

调用示例：
  curl -s -X POST http://127.0.0.1:8000/detect \
       -H 'Content-Type: application/json' \
       -d '{"scene_id": "0_xxx", "topk": 3}'
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.data.jacquard import list_scenes, parse_grasps, read_depth
from src.geometry.calibration import grasp_to_base_pose
from src.infer.predictor import AnnotationDetector, build_detector

CFG_PATH = Path("configs/pipeline.yaml")
ROOT = Path("data/raw")

_cfg = {}
_scenes = []
_detector = None
_feedback: list[dict] = []


class DetectRequest(BaseModel):
    scene_id: str
    topk: int = 5


class FeedbackRequest(BaseModel):
    cmd_id: str
    grasp_id: str
    success: bool
    failure_reason: str = ""
    latency_s: float = 0.0


app = FastAPI(title="Grasp Detection Service", version="0.1.0")


@app.on_event("startup")
def _load():
    global _cfg, _scenes, _detector
    if CFG_PATH.exists():
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f) or {}
    _scenes = list_scenes(ROOT)
    try:
        _detector = build_detector(_cfg)
    except Exception as e:
        print("[warn] 推理后端初始化失败，降级为标注模式: %s" % e)
        _detector = AnnotationDetector(_cfg)


@app.get("/health")
def health():
    return {"ok": True, "scenes": len(_scenes), "backend": _cfg.get("inference", {}).get("backend", "gt")}


@app.get("/scenes")
def scenes(limit: int = 10):
    return {"total": len(_scenes), "items": [s["id"] for s in _scenes[:limit]]}


@app.post("/detect")
def detect(req: DetectRequest):
    if not _scenes:
        raise HTTPException(status_code=503, detail="数据集为空，先解压到 data/raw")
    target = next((s for s in _scenes if s["id"] == req.scene_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="scene_id 不存在: %s" % req.scene_id)

    t0 = time.perf_counter()
    # 直接改全局配置里的 topk，detector 持有的是同一个引用
    _cfg.setdefault("grasp", {})["topk"] = req.topk
    grasps = parse_grasps(target["grasps"])
    depth = read_depth(target["depth"]) if target["depth"] else None
    cands = _detector.detect(depth, grasps)
    cam = _cfg.get("camera", {}) or {}
    ext = _cfg.get("extrinsics", {}) or {}
    poses = []
    for c in cands:
        u, v = int(round(c["x"])), int(round(c["y"]))
        z = float("nan")
        if depth is not None:
            patch = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3].astype(np.float64)
            valid = patch[np.isfinite(patch) & (patch > 0)]
            z = float(np.median(valid)) if valid.size else float("nan")
        if not np.isfinite(z) or z <= 0:
            continue
        p = grasp_to_base_pose(c["x"], c["y"], z, c["theta"], c["width"], cam, ext)
        p.update({"score": c["score"], "px": [c["x"], c["y"]]})
        poses.append(p)

    poses.sort(key=lambda x: -x["score"])
    backend_note = ("backend=onnx：GG-CNN 实际推理输出"
                    if getattr(_detector, "name", "") == "onnx"
                    else "backend=gt：当前用标注模拟检测输出，仅用于链路验证")
    return {
        "scene_id": req.scene_id,
        "n_annotation": len(grasps),
        "n_candidates": len(cands),
        "n_valid_pose": len(poses),
        "poses": poses[:req.topk],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "note": backend_note,
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    item = req.model_dump()
    item["received_at"] = time.time()
    _feedback.append(item)
    return {"accepted": True, "total_feedback": len(_feedback)}


@app.get("/stats")
def stats():
    total = len(_feedback)
    ok = sum(1 for f in _feedback if f.get("success"))
    return {"total": total, "success": ok, "success_rate": (ok / total) if total else 0.0}


if __name__ == "__main__":
    import uvicorn
    srv = (_cfg.get("server", {}) or {}) if _cfg else {}
    uvicorn.run("src.deploy.server:app", host=srv.get("host", "0.0.0.0"),
                port=int(srv.get("port", 8000)))
