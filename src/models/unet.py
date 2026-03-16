"""
U-Net 模型 for DDPM
简化版 U-Net，适合 MNIST 手写数字生成
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """时间步的正弦位置嵌入"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Downsample(nn.Module):
    """下采样块"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb):
        time_emb = self.time_mlp(time_emb)[:, :, None, None]
        h = self.conv(x)
        h = h + time_emb
        h = F.silu(h)
        out = self.residual_conv(x) + h
        return out


class Upsample(nn.Module):
    """上采样块"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear')

    def forward(self, x, time_emb):
        time_emb = self.time_mlp(time_emb)[:, :, None, None]
        x = self.upsample(x)
        h = self.conv(x)
        h = h + time_emb
        h = F.silu(h)
        return h


class UNet(nn.Module):
    """
    简化版 U-Net for MNIST

    结构:
    - 时间嵌入 + 多层 Downsample/Upsample
    - 跳跃连接
    """
    def __init__(self, in_channels=1, out_channels=1, hidden_dim=64):
        super().__init__()

        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        # 初始卷积
        self.init_conv = nn.Conv2d(in_channels, hidden_dim, 3, padding=1)

        # 下采样层
        self.down1 = Downsample(hidden_dim, hidden_dim, hidden_dim)
        self.down2 = Downsample(hidden_dim, hidden_dim * 2, hidden_dim)
        self.down3 = Downsample(hidden_dim * 2, hidden_dim * 2, hidden_dim)

        # 中间层
        self.mid_conv1 = nn.Conv2d(hidden_dim * 2, hidden_dim * 2, 3, padding=1)
        self.mid_conv2 = nn.Conv2d(hidden_dim * 2, hidden_dim * 2, 3, padding=1)

        # 上采样层
        self.up1 = Upsample(hidden_dim * 4, hidden_dim * 2, hidden_dim)
        self.up2 = Upsample(hidden_dim * 4, hidden_dim, hidden_dim)
        self.up3 = Upsample(hidden_dim * 2, hidden_dim, hidden_dim)

        # 输出层
        self.final_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, out_channels, 3, padding=1)
        )

    def forward(self, x, t):
        """
        Args:
            x: 输入图像 [B, C, H, W]
            t: 时间步 [B]
        Returns:
            噪声预测 [B, C, H, W]
        """
        # 时间嵌入
        t_emb = self.time_mlp(t)

        # 初始卷积
        x = self.init_conv(x)

        # 下采样
        d1 = self.down1(x, t_emb)
        d2 = self.down2(d1, t_emb)
        d3 = self.down3(d2, t_emb)

        # 中间层
        x = self.mid_conv1(d3)
        x = F.silu(x)
        x = self.mid_conv2(x)

        # 上采样 + 跳跃连接
        x = self.up1(torch.cat([x, d3], dim=1), t_emb)
        x = self.up2(torch.cat([x, d2], dim=1), t_emb)
        x = self.up3(torch.cat([x, d1], dim=1), t_emb)

        # 输出
        return self.final_conv(x)


if __name__ == "__main__":
    # 测试模型
    model = UNet()
    x = torch.randn(4, 1, 28, 28)
    t = torch.randint(0, 1000, (4,))
    out = model(x, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
