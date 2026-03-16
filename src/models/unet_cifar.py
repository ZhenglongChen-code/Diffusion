"""
U-Net 模型 for CIFAR-10
比 MNIST 版本更复杂，支持 RGB 输入和更深的网络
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


class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.GroupNorm(8, out_channels)

        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb):
        time_emb = self.time_mlp(time_emb)[:, :, None, None]

        h = self.conv1(x)
        h = self.bn1(h)
        h = F.silu(h)
        h = h + time_emb

        h = self.conv2(h)
        h = self.bn2(h)
        h = F.silu(h)

        out = h + self.residual_conv(x)
        return out


class Downsample(nn.Module):
    """下采样"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """上采样"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x):
        x = self.upsample(x)
        return self.conv(x)


class UNetCIFAR(nn.Module):
    """
    U-Net for CIFAR-10

    结构:
    - 更深的网络
    - 更多通道
    - 分组归一化
    """
    def __init__(self, in_channels=3, out_channels=3, hidden_dim=128):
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
        self.down1 = ResidualBlock(hidden_dim, hidden_dim, hidden_dim)
        self.down2 = ResidualBlock(hidden_dim, hidden_dim * 2, hidden_dim)
        self.down3 = ResidualBlock(hidden_dim * 2, hidden_dim * 2, hidden_dim)
        self.downsample = Downsample(hidden_dim * 2, hidden_dim * 4)

        # 中间层
        self.mid1 = ResidualBlock(hidden_dim * 4, hidden_dim * 4, hidden_dim)
        self.mid2 = ResidualBlock(hidden_dim * 4, hidden_dim * 4, hidden_dim)

        # 上采样层
        self.upsample = Upsample(hidden_dim * 4, hidden_dim * 2)
        self.up1 = ResidualBlock(hidden_dim * 6, hidden_dim * 2, hidden_dim)
        self.up2 = ResidualBlock(hidden_dim * 4, hidden_dim, hidden_dim)
        self.up3 = ResidualBlock(hidden_dim * 2, hidden_dim, hidden_dim)

        # 输出层
        self.final_norm = nn.GroupNorm(8, hidden_dim)
        self.final_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim // 2, out_channels, 3, padding=1)
        )

    def forward(self, x, t):
        # 时间嵌入
        t_emb = self.time_mlp(t)

        # 初始卷积
        x = self.init_conv(x)

        # 下采样
        d1 = self.down1(x, t_emb)
        d2 = self.down2(d1, t_emb)
        d3 = self.down3(d2, t_emb)
        d4 = self.downsample(d3)

        # 中间层
        x = self.mid1(d4, t_emb)
        x = self.mid2(x, t_emb)

        # 上采样 + 跳跃连接
        x = self.upsample(x)
        x = self.up1(torch.cat([x, d3], dim=1), t_emb)
        x = self.up2(torch.cat([x, d2], dim=1), t_emb)
        x = self.up3(torch.cat([x, d1], dim=1), t_emb)

        # 输出
        x = self.final_norm(x)
        return self.final_conv(x)


if __name__ == "__main__":
    # 测试模型
    model = UNetCIFAR()
    x = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 1000, (4,))
    out = model(x, t)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
