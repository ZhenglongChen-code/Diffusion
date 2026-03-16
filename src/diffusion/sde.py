"""
Score SDE: Score-Based Generative Modeling through Stochastic Differential Equations
实现论文：https://arxiv.org/abs/2011.13456

核心思想：
1. 用 SDE 描述扩散过程
2. 连续时间建模
3. 预测器 - 校正器采样
"""
import torch
import torch.nn as nn
import numpy as np
from abc import ABC, abstractmethod


class SDE(ABC):
    """SDE 基类"""

    @abstractmethod
    def sde(self, x, t):
        """返回 drift 和 diffusion 系数"""
        pass

    @abstractmethod
    def marginal_prob(self, x, t):
        """返回 t 时刻边缘分布的均值和标准差"""
        pass

    @abstractmethod
    def prior_sampling(self, shape, device):
        """从先验分布采样"""
        pass

    @abstractmethod
    def prior_logp(self, z):
        """计算先验分布的对数概率密度"""
        pass


class VPSDE(SDE):
    """
    方差保持 SDE (Variance Preserving SDE)
    对应于 DDPM 的连续时间极限
    """
    def __init__(self, beta_min=0.1, beta_max=20):
        """
        Args:
            beta_min: beta(t) 的最小值
            beta_max: beta(t) 的最大值
        """
        super().__init__()
        self.beta_0 = beta_min
        self.beta_1 = beta_max

    def sde(self, x, t):
        """
        SDE: dx = -0.5 * beta(t) * x * dt + sqrt(beta(t)) * dw

        Returns:
            drift: 漂移系数
            diffusion: 扩散系数
        """
        beta_t = self.beta_0 + t * (self.beta_1 - self.beta_0)
        drift = -0.5 * beta_t[:, None, None, None] * x
        diffusion = torch.sqrt(beta_t)[:, None, None, None]
        return drift, diffusion

    def marginal_prob(self, x, t):
        """
        边缘分布：x_t ~ N(mean * x_0, std^2 * I)

        Returns:
            mean: 均值系数
            std: 标准差
        """
        log_mean_coeff = -0.25 * t ** 2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0
        mean = torch.exp(log_mean_coeff[:, None, None, None]) * x
        std = torch.sqrt(1.0 - torch.exp(2.0 * log_mean_coeff[:, None, None, None]))
        return mean, std

    def prior_sampling(self, shape, device):
        """从标准正态分布采样（先验）"""
        return torch.randn(*shape, device=device)

    def prior_logp(self, z):
        """标准正态分布的对数概率密度"""
        shape = z.shape
        N = np.prod(shape[1:])
        logps = -N / 2. * np.log(2 * np.pi) - torch.sum(z ** 2, dim=(1, 2, 3)) / 2.
        return logps

    def timestep_transform(self, t):
        """时间步变换，用于数值稳定性"""
        return t


class SubVPSDE(SDE):
    """
    次方差保持 SDE (Sub-Variance Preserving SDE)
    改进版本，数值更稳定
    """
    def __init__(self, beta_min=0.1, beta_max=20):
        super().__init__()
        self.beta_0 = beta_min
        self.beta_1 = beta_max

    def sde(self, x, t):
        beta_t = self.beta_0 + t * (self.beta_1 - self.beta_0)
        drift = -0.5 * beta_t[:, None, None, None] * x
        diffusion = torch.sqrt(beta_t)[:, None, None, None]
        return drift, diffusion

    def marginal_prob(self, x, t):
        log_mean_coeff = -0.25 * t ** 2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0
        mean = torch.exp(log_mean_coeff[:, None, None, None]) * x
        std = 1 - torch.exp(2.0 * log_mean_coeff[:, None, None, None])
        std = torch.sqrt(torch.clamp(std, min=0))
        return mean, std

    def prior_sampling(self, shape, device):
        return torch.randn(*shape, device=device)

    def prior_logp(self, z):
        shape = z.shape
        N = np.prod(shape[1:])
        logps = -N / 2. * np.log(2 * np.pi) - torch.sum(z ** 2, dim=(1, 2, 3)) / 2.
        return logps


class VESDE(SDE):
    """
    方差爆炸 SDE (Variance Exploding SDE)
    对应于 Score Matching with Langevin Dynamics (SMLD)
    """
    def __init__(self, sigma_min=0.01, sigma_max=50):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def sde(self, x, t):
        drift = torch.zeros_like(x)
        diffusion = (self.sigma_min * (self.sigma_max / self.sigma_min) ** t)[:, None, None, None] * \
                    np.sqrt(np.log(self.sigma_max / self.sigma_min))
        return drift, diffusion

    def marginal_prob(self, x, t):
        std = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        mean = x
        return mean, std[:, None, None, None]

    def prior_sampling(self, shape, device):
        return torch.randn(*shape, device=device) * self.sigma_max

    def prior_logp(self, z):
        shape = z.shape
        N = np.prod(shape[1:])
        logps = -N / 2. * np.log(2 * np.pi * self.sigma_max ** 2) - torch.sum(z ** 2, dim=(1, 2, 3)) / (2 * self.sigma_max ** 2)
        return logps


class ScoreSDELoss:
    """
    Score SDE 损失函数
    去噪分数匹配
    """
    def __init__(self, sde, continuous=True):
        """
        Args:
            sde: SDE 对象
            continuous: 是否使用连续时间公式
        """
        self.sde = sde
        self.continuous = continuous

    def compute_loss(self, score_model, x0, eps=1e-5):
        """
        计算去噪分数匹配损失

        Args:
            score_model: 得分网络（预测噪声）
            x0: 原始数据
            eps: 最小时间，避免数值问题

        Returns:
            损失值，平均绝对误差
        """
        # 随机采样时间
        t = torch.rand(x0.shape[0], device=x0.device) * (1 - eps) + eps

        # 从边缘分布采样 x_t
        mean, std = self.sde.marginal_prob(x0, t)
        z = torch.randn_like(x0)
        xt = mean + std[:, None, None, None] * z

        # 得分网络输出
        score = score_model(xt, t)

        # 目标：预测 -z（负的标准正态噪声）
        target = -z

        # 加权 MSE 损失
        if self.continuous:
            # 连续时间加权
            loss = torch.mean(torch.sum((score * std[:, None, None, None] + target) ** 2, dim=[1, 2, 3]))
        else:
            loss = torch.mean(torch.sum((score - target) ** 2, dim=[1, 2, 3]))

        return loss


class Predictor(ABC):
    """预测器基类（用于采样）"""

    @abstractmethod
    def update_fn(self, score_model, x, t):
        pass


class Corrector(ABC):
    """校正器基类（用于采样）"""

    @abstractmethod
    def update_fn(self, score_model, x, t):
        pass


class LangevinCorrector(Corrector):
    """
    Langevin 校正器
    使用随机梯度 Langevin 动力学
    """
    def __init__(self, sde, snr=0.16, n_steps=1):
        self.sde = sde
        self.snr = snr
        self.n_steps = n_steps

    def update_fn(self, score_model, x, t):
        for _ in range(self.n_steps):
            score = score_model(x, t)
            grad_norm = torch.norm(score.reshape(score.shape[0], -1), dim=1).mean()
            noise = torch.randn_like(x)

            step_size = (self.snr * torch.norm(score.reshape(score.shape[0], -1), dim=1) ** 2 /
                         torch.norm(noise.reshape(noise.shape[0], -1), dim=1) ** 2)
            step_size = step_size[:, None, None, None]

            x_mean = x + step_size * score
            x = x_mean + torch.sqrt(step_size * 2) * noise

        return x, x_mean


class EulerMaruyamaPredictor(Predictor):
    """
    Euler-Maruyama 预测器
    求解 SDE 的数值方法
    """
    def __init__(self, sde, probability_flow=False):
        self.sde = sde
        self.probability_flow = probability_flow

    def update_fn(self, score_model, x, t, dt):
        # 获取 SDE 系数
        drift, diffusion = self.sde.sde(x, t)

        if self.probability_flow:
            # 概率流 ODE
            drift = drift - 0.5 * diffusion ** 2 * score_model(x, t)
            diffusion = torch.zeros_like(diffusion)

        z = torch.randn_like(x)
        x_mean = x + drift * dt
        x = x_mean + diffusion * np.sqrt(dt) * z

        return x, x_mean


class PCSampler:
    """
    Predictor-Corrector 采样器
    """
    def __init__(self, sde, predictor, corrector, num_steps=1000):
        """
        Args:
            sde: SDE 对象
            predictor: 预测器
            corrector: 校正器
            num_steps: 采样步数
        """
        self.sde = sde
        self.predictor = predictor
        self.corrector = corrector
        self.num_steps = num_steps

    @torch.no_grad()
    def sample(self, score_model, shape, device, num_samples=1):
        """
        从先验分布采样生成数据

        Args:
            score_model: 训练好的得分网络
            shape: 数据形状
            device: 设备
            num_samples: 样本数

        Returns:
            生成的样本
        """
        score_model.eval()

        # 从先验采样
        x = self.sde.prior_sampling((num_samples, *shape), device=device)

        dt = -1.0 / self.num_steps
        timesteps = torch.linspace(1, 0, self.num_steps + 1, device=device)

        for i in range(self.num_steps):
            t = torch.ones(num_samples, device=device) * timesteps[i]

            # 预测器更新
            x, x_mean = self.predictor.update_fn(score_model, x, t, dt)

            # 校正器更新
            x, x_mean = self.corrector.update_fn(score_model, x, t)

        return x_mean


def get_pc_sampler(sde_type='vp', predictor='euler_maruyama', corrector='langevin',
                   num_steps=1000, snr=0.16, n_steps=1):
    """
    工厂函数：创建 PC 采样器

    Args:
        sde_type: SDE 类型 ['vp', 'subvp', 've']
        predictor: 预测器类型
        corrector: 校正器类型
        num_steps: 采样步数
        snr: 信噪比（用于校正器）
        n_steps: 校正器步数

    Returns:
        sde, predictor, corrector, sampler
    """
    # 创建 SDE
    if sde_type == 'vp':
        sde = VPSDE()
    elif sde_type == 'subvp':
        sde = SubVPSDE()
    elif sde_type == 've':
        sde = VESDE()
    else:
        raise ValueError(f"Unknown SDE type: {sde_type}")

    # 创建预测器
    if predictor == 'euler_maruyama':
        predictor = EulerMaruyamaPredictor(sde)
    else:
        raise ValueError(f"Unknown predictor: {predictor}")

    # 创建校正器
    if corrector == 'langevin':
        corrector = LangevinCorrector(sde, snr=snr, n_steps=n_steps)
    else:
        raise ValueError(f"Unknown corrector: {corrector}")

    # 创建采样器
    sampler = PCSampler(sde, predictor, corrector, num_steps=num_steps)

    return sde, predictor, corrector, sampler


if __name__ == "__main__":
    # 测试 VPSDE
    sde = VPSDE()
    x0 = torch.randn(4, 3, 32, 32)
    t = torch.rand(4)

    mean, std = sde.marginal_prob(x0, t)
    print(f"x0 shape: {x0.shape}")
    print(f"mean shape: {mean.shape}")
    print(f"std shape: {std.shape}")

    # 测试先验采样
    prior = sde.prior_sampling((4, 3, 32, 32), 'cpu')
    print(f"prior shape: {prior.shape}")
