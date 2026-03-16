"""
NCSN++ 模型
用于 Score SDE 的得分网络
基于：Score-Based Generative Modeling through Stochastic Differential Equations
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class GaussianFourierProjection(nn.Module):
    """高斯傅里叶投影用于时间嵌入"""
    def __init__(self, embedding_dim=256, scale=1.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embedding_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Dense(nn.Module):
    """全连接层"""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return self.fc(x)


class TimestepEmbedding(nn.Module):
    """时间步嵌入"""
    def __init__(self, embedding_dim):
        super().__init__()
        self.fourier = GaussianFourierProjection(embedding_dim)
        self.dense1 = Dense(embedding_dim, embedding_dim * 4)
        self.dense2 = Dense(embedding_dim * 4, embedding_dim)

    def forward(self, t):
        t = torch.log(t)
        t = self.fourier(t)
        t = F.silu(self.dense1(t))
        return self.dense2(t)


class ResNetBlock(nn.Module):
    """ResNet 块"""
    def __init__(self, in_channels, out_channels, temb_dim, dropout=0.1):
        super().__init__()

        self.norm1 = nn.GroupNorm(4, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.temb_proj = Dense(temb_dim, out_channels)

        self.norm2 = nn.GroupNorm(4, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, temb):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)

        temb = self.temb_proj(F.silu(temb))[:, :, None, None]
        h = h + temb

        h = F.silu(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.residual_conv(x)


class Downsample(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return self.conv(x)


class NCSNPP(nn.Module):
    """
    NCSN++ 架构
    用于连续时间 Score SDE
    """
    def __init__(self, in_channels=3, out_channels=3, num_filters=128,
                 dropout=0.1, num_scales=4, center_cov=False):
        super().__init__()

        self.num_scales = num_scales
        self.center_cov = center_cov

        # 时间嵌入
        self.temb = TimestepEmbedding(num_filters * 4)

        # 初始卷积
        self.conv_init = nn.Conv2d(in_channels, num_filters, 3, padding=1)

        # 下采样层
        self.down_layers = nn.ModuleList()
        channels = [num_filters]
        for i in range(num_scales):
            in_ch = channels[-1]
            out_ch = num_filters * (2 ** i) if i == 0 else num_filters * (2 ** i)
            self.down_layers.append(ResNetBlock(in_ch, out_ch, num_filters * 4, dropout))
            channels.append(out_ch)
            if i < num_scales - 1:
                self.down_layers.append(Downsample(out_ch))

        # 中间层
        self.mid = nn.ModuleList([
            ResNetBlock(channels[-1], channels[-1], num_filters * 4, dropout),
            ResNetBlock(channels[-1], channels[-1], num_filters * 4, dropout)
        ])

        # 上采样层
        self.up_layers = nn.ModuleList()
        for i in range(num_scales):
            in_ch = channels[-1] + channels[-2 - i]
            out_ch = num_filters * (2 ** (num_scales - 1 - i))
            self.up_layers.append(ResNetBlock(in_ch, out_ch, num_filters * 4, dropout))
            if i < num_scales - 1:
                self.up_layers.append(Upsample(out_ch))

        # 输出层
        self.norm_out = nn.GroupNorm(4, num_filters)
        self.conv_out = nn.Conv2d(num_filters, out_channels, 3, padding=1)

        if center_cov:
            self.conv_var = nn.Conv2d(num_filters, out_channels, 3, padding=1)

    def forward(self, x, t):
        # 时间嵌入
        temb = self.temb(t)

        # 初始卷积
        h = self.conv_init(x)

        # 下采样
        skips = [h]
        for layer in self.down_layers:
            if isinstance(layer, Downsample):
                h = layer(h)
            else:
                h = layer(h, temb)
            skips.append(h)

        # 中间层
        for layer in self.mid:
            h = layer(h, temb)

        # 上采样
        for i, layer in enumerate(self.up_layers):
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = layer(torch.cat([h, skips.pop(-1)], dim=1), temb)

        # 输出
        h = F.silu(self.norm_out(h))
        out = self.conv_out(h)

        if self.center_cov:
            log_var = self.conv_var(h)
            return out, log_var

        return out


if __name__ == "__main__":
    # 测试模型
    model = NCSNPP()
    x = torch.randn(4, 3, 32, 32)
    t = torch.rand(4) * 1000 + 0.01
    out = model(x, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
