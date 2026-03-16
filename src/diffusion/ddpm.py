"""
DDPM: Denoising Diffusion Probabilistic Models
实现论文：https://arxiv.org/abs/2006.11239
"""
import torch
import torch.nn as nn
import numpy as np


class DDPMScheduler:
    """
    DDPM 噪声调度器

    管理前向扩散过程（加噪）和反向过程（去噪）的噪声调度
    """
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                 beta_schedule='linear'):
        """
        Args:
            num_timesteps: 扩散步数 T
            beta_start: 线性噪声调度起始值
            beta_end: 线性噪声调度结束值
            beta_schedule: 噪声调度类型 ['linear', 'cosine']
        """
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        if beta_schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif beta_schedule == 'cosine':
            # 余弦噪声调度（Improved DDPM）
            s = 0.008
            t = torch.linspace(0, num_timesteps, num_timesteps + 1)
            alphas_cumprod = torch.cos((t / num_timesteps + s) / (1 + s) * torch.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            self.betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(self.betas, 0, 0.999)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        # 预计算常用值
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])

        # 用于后验计算
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recip_one_minus_alphas_cumprod = torch.sqrt(1.0 / (1.0 - self.alphas_cumprod))

        # 后验方差
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x0, t, noise=None):
        """
        前向扩散过程：q(x_t | x_0)
        直接根据 t 时刻的累积噪声采样

        Args:
            x0: 原始图像 [B, C, H, W]
            t: 时间步 [B]
            noise: 噪声，默认从标准正态分布采样

        Returns:
            xt: t 时刻的噪声图像
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)

        xt = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
        return xt

    def q_posterior(self, x0, xt, t):
        """
        计算后验分布 q(x_{t-1} | x_t, x_0) 的均值和方差

        Returns:
            posterior_mean, posterior_variance, posterior_log_variance_clipped
        """
        posterior_mean = (
            torch.sqrt(self.alphas[t].view(-1, 1, 1, 1) / (1 - self.alphas_cumprod[t].view(-1, 1, 1, 1))) *
            (xt - torch.sqrt(1 - self.alphas_cumprod[t].view(-1, 1, 1, 1)) * torch.sqrt(1 - self.alphas[t].view(-1, 1, 1, 1)) / (1 - self.alphas_cumprod[t].view(-1, 1, 1, 1)) * x0)
        )

        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
        posterior_log_variance_clipped = torch.log(
            torch.clamp(posterior_variance, min=1e-20)
        )

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_sample(self, model, xt, t, model_mean=None, model_variance=None):
        """
        反向扩散过程：从 p(x_{t-1} | x_t) 采样

        Args:
            model: U-Net 模型，预测噪声
            xt: t 时刻的图像
            t: 时间步

        Returns:
            x_{t-1} 样本
        """
        # 预测噪声
        predicted_noise = model(xt, t)

        # 计算模型预测的 x0
        x0_pred = (
            xt - torch.sqrt(1 - self.alphas_cumprod[t].view(-1, 1, 1, 1)) * predicted_noise
        ) / torch.sqrt(self.alphas_cumprod[t].view(-1, 1, 1, 1))

        # 后验均值
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)

        posterior_mean = (
            torch.sqrt(alpha_t) * (xt - (1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t) * predicted_noise)
            + (1 - alpha_cumprod_t) / torch.sqrt(1 - alpha_cumprod_t) * torch.sqrt(alpha_t) * x0_pred
        ) / (1 - alpha_cumprod_t + alpha_t * (1 - alpha_cumprod_t))

        # 更简单的公式
        posterior_mean = (
            torch.sqrt(1.0 / self.alphas[t].view(-1, 1, 1, 1)) *
            (xt - self.betas[t].view(-1, 1, 1, 1) / torch.sqrt(1 - self.alphas_cumprod[t].view(-1, 1, 1, 1)) * predicted_noise)
        )

        # 方差
        posterior_variance = self.posterior_variance[t].view(-1, 1, 1, 1)
        posterior_log_variance_clipped = torch.log(torch.clamp(posterior_variance, min=1e-20))

        # 采样
        if t[0] == 0:
            # t=0 时不加噪声
            return posterior_mean, x0_pred
        else:
            noise = torch.randn_like(xt)
            return posterior_mean + torch.exp(0.5 * posterior_log_variance_clipped) * noise, x0_pred

    @torch.no_grad()
    def sample(self, model, shape, device, num_samples=1):
        """
        完整采样过程：从纯噪声生成图像

        Args:
            model: 训练好的 U-Net
            shape: 图像形状 (C, H, W)
            device: 设备
            num_samples: 生成样本数

        Returns:
            生成的图像
        """
        model.eval()

        # 从标准正态分布采样
        x = torch.randn(num_samples, *shape, device=device)

        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)
            x, _ = self.p_sample(model, x, t_batch)

        return x


class DDPMLoss(nn.Module):
    """
    DDPM 训练损失
    简化版：只预测噪声，使用 MSE 损失
    """
    def __init__(self, scheduler):
        super().__init__()
        self.scheduler = scheduler
        self.mse = nn.MSELoss()

    def forward(self, model, x0):
        """
        Args:
            model: U-Net 模型
            x0: 原始图像

        Returns:
            损失值
        """
        # 随机采样时间步
        t = torch.randint(0, self.scheduler.num_timesteps, (x0.shape[0],), device=x0.device)

        # 随机噪声
        noise = torch.randn_like(x0)

        # 加噪
        xt = self.scheduler.q_sample(x0, t, noise)

        # 预测噪声
        predicted_noise = model(xt, t)

        # 损失
        loss = self.mse(predicted_noise, noise)
        return loss


if __name__ == "__main__":
    # 测试
    scheduler = DDPMScheduler(num_timesteps=100)
    x0 = torch.randn(4, 1, 28, 28)
    t = torch.randint(0, 100, (4,))

    xt = scheduler.q_sample(x0, t)
    print(f"x0 shape: {x0.shape}")
    print(f"xt shape: {xt.shape}")
    print(f"t: {t}")
