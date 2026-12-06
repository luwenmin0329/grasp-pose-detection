# -*- coding: utf-8 -*-
"""GG-CNN：生成式抓取卷积网络（Morrison et al., 2018）。

输入 1×300×300 深度图，输出 4 个通道（都是 300×300）：
    quality : 每个像素作为抓取中心的置信度（0~1）
    sin2t   : sin(2θ)
    cos2t   : cos(2θ)
    width   : 夹爪张开宽度（0~1，推理时乘回最大宽度）

用 sin/cos 双通道表示角度，是为了避开 0/180° 的周期跳变——
直接回归角度时 0° 和 180° 数值上差 180，实际却是同一个抓取方向。

结构是编码器-解码器全卷积，约 0.8M 参数，CPU 可跑。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class GGCNN(nn.Module):
    def __init__(self, input_channels: int = 1, output_channels: int = 4):
        super().__init__()
        # 编码器：stride=2 直卷积，尺寸精确减半 300 -> 150 -> 75 -> 38 -> 19
        self.enc0 = _cbr(input_channels, 64)      # 300
        self.enc1 = _cbr(64, 64)                  # 150（前置 pool）
        self.enc2 = _cbr(64, 128)                 # 75
        self.enc3 = _cbr(128, 128)                # 38
        self.enc4 = _cbr(128, 128)                # 19
        self.pool = nn.MaxPool2d(2, 2, ceil_mode=True)

        # 解码：上采样 + 跳连拼接 + 卷积，每级通道数显式写出
        self.dec1 = _cbr(128 + 128, 64)           # 19 -> 38（e4 128 + e3 128）
        self.dec2 = _cbr(64 + 128, 64)            # 38 -> 75（d3 64 + e2 128）
        self.dec3 = _cbr(64 + 64, 64)             # 75 -> 150（d2 64 + e1 64）
        self.dec4 = _cbr(64 + 64, 64)             # 150 -> 300（d1 64 + e0 64）
        self.head = nn.Conv2d(64, output_channels, kernel_size=1)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)

    @staticmethod
    def _up(x: torch.Tensor, skip: torch.Tensor, block: nn.Sequential) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat((x, skip), dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)                 # 300, 64
        e1 = self.enc1(self.pool(e0))     # 150, 64
        e2 = self.enc2(self.pool(e1))     # 75,  128
        e3 = self.enc3(self.pool(e2))     # 38,  128
        e4 = self.enc4(self.pool(e3))     # 19,  128

        d3 = self._up(e4, e3, self.dec1)  # 38,  64
        d2 = self._up(d3, e2, self.dec2)  # 75,  64
        d1 = self._up(d2, e1, self.dec3)  # 150, 64
        d0 = self._up(d1, e0, self.dec4)  # 300, 64

        out = self.head(d0)
        quality = torch.sigmoid(out[:, 0:1])
        sin2t = torch.tanh(out[:, 1:2])
        cos2t = torch.tanh(out[:, 2:3])
        width = torch.sigmoid(out[:, 3:4])
        return torch.cat((quality, sin2t, cos2t, width), dim=1)


class GGCNNLoss(nn.Module):
    """加权损失：quality 主要在标注区域算，避免背景像素淹没梯度。

    这是 GG-CNN 的关键细节——整张图无差别算 MSE 时，
    99% 的背景会把模型拉向"处处都不会抓"，输出全零。
    所以负样本只按 0.1 权重、且在正样本存在时才参与。
    """

    def __init__(self, quality_weight: float = 1.0, angle_weight: float = 1.0,
                 width_weight: float = 0.5):
        super().__init__()
        self.wq = quality_weight
        self.wa = angle_weight
        self.ww = width_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict:
        # mask 可能是 [B,H,W]，统一扩成 [B,1,H,W] 才能和通道张量对齐
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        pos = mask > 0.5
        neg = ~pos
        q_pred, q_true = pred[:, 0:1], target[:, 0:1]
        if pos.any():
            q_loss = F.mse_loss(q_pred[pos], q_true[pos])
            if neg.any():
                q_loss = q_loss + 0.1 * F.mse_loss(q_pred[neg], q_true[neg])
        else:
            q_loss = F.mse_loss(q_pred, q_true)

        if pos.any():
            a_pred, a_true = pred[:, 1:3], target[:, 1:3]
            a_mask = pos.expand_as(a_pred)
            a_loss = F.mse_loss(a_pred[a_mask], a_true[a_mask])
            w_loss = F.mse_loss(pred[:, 3:4][pos], target[:, 3:4][pos])
        else:
            a_loss = F.mse_loss(pred[:, 1:3], target[:, 1:3])
            w_loss = F.mse_loss(pred[:, 3:4], target[:, 3:4])

        total = self.wq * q_loss + self.wa * a_loss + self.ww * w_loss
        return {"total": total, "quality": q_loss.detach(),
                "angle": a_loss.detach(), "width": w_loss.detach()}
