"""
Improved DDPM
实现论文：https://arxiv.org/abs/2102.09672

改进点：
1. 余弦噪声调度 (cosine noise schedule)
2. 学习方差 (learned variance)
3. 重要性采样 (importance sampling)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ImprovedDDPMScheduler:
    """
    Improved DDPM 噪声调度器
    """
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                 beta_schedule='cosine'):
        self.num_timesteps = num_timesteps

        if beta_schedule == 'cosine':
            # 余弦噪声调度
            s = 0.008
            t = torch.linspace(0, num_timesteps, num_timesteps + 1)
            alphas_cumprod = torch.cos((t / num_timesteps + s) / (1 + s) * torch.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            self.betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(self.betas, 0, 0.999)
        elif beta_schedule == 'linear':
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])

        # 常用值
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recip_one_minus_alphas_cumprod = torch.sqrt(1.0 / (1.0 - self.alphas_cumprod))

        # 后验方差
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )

    def q_sample(self, x0, t, noise=None):
        """前向扩散过程"""
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t)

        return sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

    def q_posterior_mean_variance(self, x0, xt, t):
        """计算后验分布的均值和方差"""
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t)
        sqrt_recip_alphas_cumprod_t = self._extract(self.sqrt_recip_alphas_cumprod, t)
        sqrt_recip_one_minus_alphas_cumprod_t = self._extract(self.sqrt_recip_one_minus_alphas_cumprod, t)

        posterior_mean = (
            sqrt_recip_alphas_cumprod_t * xt -
            sqrt_recip_one_minus_alphas_cumprod_t * torch.sqrt(1 - self.alphas_cumprod[t].view(-1, 1, 1, 1))
        ) / torch.sqrt(1 - self.alphas_cumprod[t].view(-1, 1, 1, 1) + 1e-8) * x0 + \
            sqrt_alphas_cumprod_t * xt

        posterior_variance = self._extract(self.posterior_variance, t)
        posterior_log_variance_clipped = self._extract(self.posterior_log_variance_clipped, t)

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _extract(self, a, t):
        """从数组中提取对应 t 的值"""
        return a[t].view(-1, 1, 1, 1)

    @torch.no_grad()
    def p_sample(self, model, xt, t, clip_denoised=True, denoised_fn=None, cond_fn=None):
        """
        反向采样一步

        Args:
            model: 模型，返回 (mean, var) 或 noise
            xt: 当前图像
            t: 时间步
            clip_denoised: 是否裁剪预测结果

        Returns:
            x_{t-1} 和预测的 x0
        """
        out = model(xt, t)

        # 如果模型输出包含方差
        if isinstance(out, tuple):
            model_output, model_variance = out
        else:
            model_output = out
            # 使用固定方差
            model_variance = self._extract(self.posterior_variance, t)
            model_log_variance = self._extract(self.posterior_log_variance_clipped, t)

        # 从噪声预测中计算 x0
        sqrt_recip_alphas_cumprod_t = self._extract(self.sqrt_recip_alphas_cumprod, t)
        sqrt_recip_one_minus_alphas_cumprod_t = self._extract(self.sqrt_recip_one_minus_alphas_cumprod, t)

        pred_x0 = (xt - sqrt_recip_one_minus_alphas_cumprod_t * model_output) * sqrt_recip_alphas_cumprod_t

        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, -1, 1)

        if denoised_fn is not None:
            pred_x0 = denoised_fn(pred_x0)

        # 计算后验均值
        posterior_mean, _, _ = self.q_posterior_mean_variance(pred_x0, xt, t)

        # 采样
        if t[0] == 0:
            return posterior_mean, pred_x0
        else:
            noise = torch.randn_like(xt)
            return posterior_mean + torch.exp(0.5 * model_log_variance) * noise, pred_x0

    @torch.no_grad()
    def sample(self, model, shape, device, num_samples=1, progress=True):
        """完整采样过程"""
        model.eval()

        x = torch.randn(num_samples, *shape, device=device)

        indices = list(range(self.num_timesteps))[::-1]
        if progress:
            from tqdm import tqdm
            indices = tqdm(indices)

        for i in indices:
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            x, _ = self.p_sample(model, x, t)

        return x


class ImprovedDDPMLoss(nn.Module):
    """
    Improved DDPM 损失函数

    支持：
    1. 简单损失（预测噪声）
    2. 学习方差
    3. 重要性采样
    """
    def __init__(self, scheduler, use_kl=False, learn_variance=False):
        super().__init__()
        self.scheduler = scheduler
        self.use_kl = use_kl  # 是否使用 KL 散度
        self.learn_variance = learn_variance  # 是否学习方差
        self.mse = nn.MSELoss(reduction='none')

    def _vb_terms_bpd(self, model_output, x0, xt, t, clip_denoised=False):
        """计算变分下界项"""
        # 从预测噪声中恢复 x0
        sqrt_recip_alphas_cumprod_t = self.scheduler._extract(
            self.scheduler.sqrt_recip_alphas_cumprod, t
        )
        sqrt_recip_one_minus_alphas_cumprod_t = self.scheduler._extract(
            self.scheduler.sqrt_recip_one_minus_alphas_cumprod, t
        )

        pred_x0 = (xt - sqrt_recip_one_minus_alphas_cumprod_t * model_output) * sqrt_recip_alphas_cumprod_t

        if clip_denoised:
            pred_x0 = torch.clamp(pred_x0, -1, 1)

        # 真实后验
        true_mean, _, true_log_variance_clipped = self.scheduler.q_posterior_mean_variance(x0, xt, t)

        # 预测后验
        pred_mean, _, pred_log_variance_clipped = self.scheduler.q_posterior_mean_variance(pred_x0, xt, t)

        # KL 散度
        kl = 0.5 * (
            -1.0 +
            pred_log_variance_clipped - true_log_variance_clipped +
            torch.exp(pred_log_variance_clipped - true_log_variance_clipped) +
            (true_mean - pred_mean) ** 2 / torch.exp(pred_log_variance_clipped)
        )
        kl = torch.mean(kl.reshape(kl.shape[0], -1), dim=1)

        # 负对数似然（t=0 时）
        decoder_nll = -self._discretized_gaussian_log_likelihood(x0, means=pred_x0)
        decoder_nll = torch.mean(decoder_nll.reshape(decoder_nll.shape[0], -1), dim=1)

        # 选择损失
        loss = torch.where(t == 0, decoder_nll, kl)

        return loss

    def _discretized_gaussian_log_likelihood(self, x0, means, log_scales=None):
        """离散高斯对数似然"""
        if log_scales is None:
            log_scales = torch.zeros_like(x0)

        centered_x = x0 - means
        inv_stdv = torch.exp(-log_scales)
        plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
        minus_in = inv_stdv * (centered_x - 1.0 / 255.0)

        cdf_plus = torch.sigmoid(plus_in)
        cdf_minus = torch.sigmoid(minus_in)

        log_cdf_plus = plus_in - F.softplus(plus_in)
        log_one_minus_cdf_minus = -F.softplus(minus_in)

        log_probs = torch.where(
            centered_x < -0.5,
            log_one_minus_cdf_minus,
            torch.where(centered_x > 0.5, log_cdf_plus, torch.log(cdf_plus - cdf_minus + 1e-7))
        )

        return log_probs

    def forward(self, model, x0, t=None):
        """
        计算损失

        Args:
            model: U-Net 模型
            x0: 原始图像
            t: 时间步，默认随机采样

        Returns:
            损失值
        """
        if t is None:
            t = torch.randint(0, self.scheduler.num_timesteps, (x0.shape[0],), device=x0.device)

        noise = torch.randn_like(x0)
        xt = self.scheduler.q_sample(x0, t, noise)

        # 预测
        model_output = model(xt, t)

        if self.use_kl:
            loss = self._vb_terms_bpd(model_output, x0, xt, t, clip_denoised=True)
            loss = loss.mean()
        else:
            # 简单 MSE 损失
            loss = self.mse(model_output, noise)
            loss = loss.mean(dim=[1, 2, 3])
            loss = loss.mean()

        return loss


if __name__ == "__main__":
    # 测试
    scheduler = ImprovedDDPMScheduler(num_timesteps=100, beta_schedule='cosine')
    x0 = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 100, (4,))

    xt = scheduler.q_sample(x0, t)
    print(f"x0 shape: {x0.shape}")
    print(f"xt shape: {xt.shape}")
    print(f"Betas range: [{scheduler.betas.min():.6f}, {scheduler.betas.max():.6f}]")
