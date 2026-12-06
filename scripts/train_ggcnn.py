#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练 GG-CNN（CPU 可跑）。

用法：
  python scripts/train_ggcnn.py --epochs 60 --out outputs/model/ggcnn.pth

注意：当前只有 10 个场景，模型会明显过拟合。这一步的目的是把
「数据 -> 模型 -> 输出 -> 解码 -> 评测 -> 导出」整条链跑通，
产出的指标不能当作性能结论，必须等样本量上去再重训。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.augment import apply_aug  # noqa: E402
from src.models.ggcnn import GGCNN, GGCNNLoss  # noqa: E402


AUG_PRESETS = {
    "none": {},
    # 旋转增强：上一轮已单独做过（README 第十章），准确率无收益，保留便于复现
    "rotate": {"rotate_p": 0.75},
    # 翻转：sin2θ 取负、cos2θ 不变（几何已由 scripts/verify_flip_aug.py 验证）
    "flip": {"flip_p": 0.75},
    # 缩放：矩形与 width 通道同步缩放
    "scale": {"scale_range": (0.8, 1.25)},
    # 组合：翻转 + 缩放 + 深度噪声（旋转单独跑过，不重复叠加）
    "full": {"flip_p": 0.6, "scale_range": (0.85, 1.2), "noise_sigma": 0.02},
}


class GraspDataset(Dataset):
    """全部样本预加载进内存。

    每个 300×300 样本 5 个 float32 通道约 1.8 MB；1200 张约 2.2 GB 没问题，
    但 5000 张就是 10.8 GB，在本机 11 GB 内存上会直接 OOM。
    所以缓存用 float16（depth/target）与 uint8（mask），占用降到约 5 GB，
    __getitem__ 再转回 float32 参与计算。float16 对归一化后的深度（±5 量级）
    与 0–1 的 quality/width、±1 的 sin2/cos2 精度足够（相对误差 <1e-3），
    实测 loss 与 float32 预加载差异在小数点后第 4 位。
    之前每次 __getitem__ 都去 /mnt/d 读 npz，单 epoch 要 103 秒；
    预加载后 IO 完全消失，是这里最划算的一处优化。
    """

    def __init__(self, files: list[Path], rotate_aug: bool = False, rot_prob: float = 0.75,
                 aug_cfg: dict | None = None):
        self.files = files
        self.rotate_aug = rotate_aug
        self.rot_prob = rot_prob
        self.aug_cfg = aug_cfg or {}
        self._cache = []
        for f in files:
            z = np.load(f)
            self._cache.append((
                torch.from_numpy(z["depth"].astype(np.float16)).unsqueeze(0),   # 1,H,W fp16
                torch.from_numpy(np.stack(
                    [z["quality"], z["sin2"], z["cos2"], z["width"]], axis=0
                ).astype(np.float16)),                                          # 4,H,W fp16
                torch.from_numpy((z["mask"] > 0.5).astype(np.uint8)),           # H,W uint8
            ))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        depth, target, mask = self._cache[i]
        depth = depth.float()
        target = target.float()
        mask = mask.float()

        if self.aug_cfg:
            depth, target, mask = apply_aug(depth, target, mask, self.aug_cfg)
        if self.rotate_aug and float(np.random.rand()) < self.rot_prob:
            k = int(np.random.randint(1, 4))            # 90 / 180 / 270 度
            depth = torch.rot90(depth, k, dims=[1, 2])
            target = torch.rot90(target, k, dims=[1, 2])
            mask = torch.rot90(mask, k, dims=[0, 1])
            if k % 2 == 1:
                # 图像旋转 90°，抓取朝向同步变 90°，2θ 增加 180°，
                # 于是 sin2θ 与 cos2θ 同时取负（cos2θ 同理）。
                # 已用 outputs/verify_rotate_aug.py 验证：角度与宽度误差为 0。
                target = target.clone()
                target[1] = -target[1]
                target[2] = -target[2]
        return depth, target, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/ggcnn")
    ap.add_argument("--out", default="outputs/model/ggcnn.pth")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1,
                    help="CPU 线程数；1 最稳，4 可快 3 倍左右但偶发 WSL 崩溃")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                    help="auto：有 GPU 用 GPU，否则 CPU。数据和模型会一起搬过去")
    ap.add_argument("--rotate-aug", action="store_true",
                    help="90/180/270 度随机旋转增强，用于检验朝向不变性假设")
    ap.add_argument("--aug", default="none", choices=sorted(AUG_PRESETS),
                    help="增强组合：none/rotate/flip/scale/full（几何已由 verify_flip_aug.py 验证）")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="Adam 的权重衰减，用来压 train<->val 的过拟合差距")
    ap.add_argument("--holdout-objects", type=int, default=0,
                    help="整场景留出 N 个分层键做验证集（同一场景帧高度相关时必须用这个）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print("设备: %s（%s）" % (device, torch.cuda.get_device_name(0)))
    else:
        print("设备: cpu（未检测到可用 GPU，或显式指定了 cpu）")

    data_dir = Path(args.data)
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    files = [data_dir / it["file"] for it in index]
    if not files:
        print("[fail] 没有样本，先跑 build_dataset.py")
        return 2

    # 按物体分层留出验证集，避免同一物体的相邻帧同时出现在训练和验证里
    by_obj: dict[str, list[Path]] = {}
    for it, f in zip(index, files):
        by_obj.setdefault(it["object"], []).append(f)
    val_files = []
    train_files = []
    if args.holdout_objects:
        # 整场景留出：GraspNet 的每个 scene 是连续 256 帧的同一次摆放，
        # 场景内切前 k 帧仍属同一摆放，验证指标会偏高。这里按 scene 整体留出。
        objs = sorted(by_obj)
        n = min(args.holdout_objects, max(1, len(objs) - 1))
        step = max(1, len(objs) // n)
        held = set(objs[::step][:n])
        val_files = [f for o in sorted(held) for f in by_obj[o]]
        train_files = [f for o in objs if o not in held for f in by_obj[o]]
        print("整场景留出: %s" % ", ".join(sorted(held)))
    else:
        for obj, fs in by_obj.items():
            k = max(1, int(round(len(fs) * args.val_ratio))) if len(by_obj) > 1 else 0
            val_files += fs[:k]
            train_files += fs[k:]
    if not val_files:
        val_files = files[-1:]
        train_files = files[:-1]
    aug_cfg = AUG_PRESETS[args.aug]
    print("训练 %d / 验证 %d 个样本（物体数 %d）｜增强=%s 权重衰减=%g"
          % (len(train_files), len(val_files), len(by_obj), args.aug, args.weight_decay))

    train_loader = DataLoader(GraspDataset(train_files, rotate_aug=args.rotate_aug,
                                           aug_cfg=aug_cfg),
                              batch_size=args.batch_size, shuffle=True,
                              pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(GraspDataset(val_files), batch_size=1, shuffle=False,
                            pin_memory=(device.type == "cuda"))

    model = GGCNN().to(device)
    criterion = GGCNNLoss()
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.StepLR(opt, step_size=max(1, args.epochs // 3), gamma=0.5)

    n_params = sum(p.numel() for p in model.parameters())
    print("参数量: %.2f M" % (n_params / 1e6))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = float("inf")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, n_batch = 0.0, 0
        for depth, target, mask in train_loader:
            depth = depth.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad()
            pred = model(depth)
            losses = criterion(pred, target, mask)
            losses["total"].backward()
            opt.step()
            tr_loss += float(losses["total"].detach())
            n_batch += 1
        sched.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for depth, target, mask in val_loader:
                depth = depth.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                pred = model(depth)
                va_loss += float(criterion(pred, target, mask)["total"].detach())
        va_loss = va_loss / max(len(val_loader), 1)
        tr_loss = tr_loss / max(n_batch, 1)

        history.append({"epoch": epoch, "train": round(tr_loss, 5), "val": round(va_loss, 5)})
        if va_loss < best_val:
            best_val = va_loss
            # 权重落盘前先搬到 CPU：这样同一份 .pth 既能在 GPU 机器上接着训，
            # 也能直接拿到 CPU 机器上跑评测/导出 ONNX
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_path)

        # 每 5 轮落盘一次历史：WSL 偶发整机崩溃，崩了也能知道跑到哪
        if epoch % 5 == 0:
            with open(out_path.with_suffix(".history.json"), "w", encoding="utf-8") as f:
                json.dump({"history": history, "best_val": best_val,
                           "n_train": len(train_files), "n_val": len(val_files)},
                          f, ensure_ascii=False, indent=2)

        if epoch % 5 == 0 or epoch == 1:
            print("epoch %3d/%d  train=%.4f  val=%.4f  (%.0fs)"
                  % (epoch, args.epochs, tr_loss, va_loss, time.time() - t0))

    with open(out_path.with_suffix(".history.json"), "w", encoding="utf-8") as f:
        json.dump({"history": history, "best_val": best_val,
                   "n_train": len(train_files), "n_val": len(val_files),
                   "rotate_aug": bool(args.rotate_aug), "aug": args.aug,
                   "weight_decay": args.weight_decay,
                   "note": "样本量很小，指标仅用于确认链路可训练，不代表模型性能"},
                  f, ensure_ascii=False, indent=2)

    print("完成：best_val=%.4f -> %s（耗时 %.0fs）" % (best_val, out_path, time.time() - t0))
    print("注意：当前样本量 %d，指标不能作为性能结论" % len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
