"""
PC Sampler for Score SDE
Predictor-Corrector 采样
"""
import torch
from tqdm import tqdm


class SDEPCSampler:
    """
    Predictor-Corrector 采样器 for Score SDE
    """
    def __init__(self, sde, num_steps=1000, snr=0.16, n_corrector=1):
        """
        Args:
            sde: SDE 对象（VPSDE, SubVPSDE, 或 VESDE）
            num_steps: 采样步数
            snr: 信噪比，用于 Langevin 校正器
            n_corrector: 校正器更新步数
        """
        self.sde = sde
        self.num_steps = num_steps
        self.snr = snr
        self.n_corrector = n_corrector

    @torch.no_grad()
    def sample(self, score_model, shape, device, num_samples=1, progress=True):
        """
        PC 采样

        Args:
            score_model: 得分网络（NCSNPP）
            shape: 图像形状 (C, H, W)
            device: 设备
            num_samples: 样本数
            progress: 显示进度条

        Returns:
            生成的图像
        """
        score_model.eval()

        # 从先验分布采样
        x = self.sde.prior_sampling((num_samples, *shape), device=device)

        # 时间步
        timesteps = torch.linspace(1, 0, self.num_steps + 1, device=device)
        dt = -1.0 / self.num_steps

        if progress:
            timesteps = tqdm(timesteps[:-1], desc="PC Sampling", leave=False)

        for i, t in enumerate(timesteps):
            t_batch = torch.ones(num_samples, device=device) * t

            # === 预测器更新 (Euler-Maruyama) ===
            drift, diffusion = self.sde.sde(x, t_batch)

            # 得分函数
            score = score_model(x, t_batch)

            # 概率流 ODE 更新
            drift_ode = drift - 0.5 * diffusion ** 2 * score
            x = x + drift_ode * dt

            # === 校正器更新 (Langevin MCMC) ===
            for _ in range(self.n_corrector):
                score = score_model(x, t_batch)

                # 计算步长
                grad_norm = torch.norm(score.reshape(num_samples, -1), dim=1)
                noise_norm = torch.norm(torch.randn_like(score).reshape(num_samples, -1), dim=1)
                step_size = (self.snr * grad_norm / noise_norm) ** 2
                step_size = step_size[:, None, None, None]

                # Langevin 更新
                x_mean = x + step_size * score
                noise = torch.randn_like(x)
                x = x_mean + torch.sqrt(2 * step_size) * noise

        return x

    @torch.no_grad()
    def sample_predictor_only(self, score_model, shape, device, num_samples=1,
                               progress=True, probability_flow=True):
        """
        仅使用预测器采样（概率流 ODE）

        Args:
            score_model: 得分网络
            shape: 图像形状
            device: 设备
            num_samples: 样本数
            progress: 显示进度条
            probability_flow: 是否使用概率流 ODE

        Returns:
            生成的图像
        """
        score_model.eval()

        # 从先验分布采样
        x = self.sde.prior_sampling((num_samples, *shape), device=device)

        # 时间步
        timesteps = torch.linspace(1, 0, self.num_steps + 1, device=device)
        dt = -1.0 / self.num_steps

        if progress:
            timesteps = tqdm(timesteps[:-1], desc="ODE Sampling", leave=False)

        for t in timesteps:
            t_batch = torch.ones(num_samples, device=device) * t

            drift, diffusion = self.sde.sde(x, t_batch)
            score = score_model(x, t_batch)

            if probability_flow:
                # 概率流 ODE
                drift = drift - 0.5 * diffusion ** 2 * score
                x = x + drift * dt
            else:
                # 标准 SDE
                z = torch.randn_like(x)
                x = x + drift * dt + diffusion * torch.sqrt(torch.tensor(-dt).to(device)) * z

        return x


def get_score_sampler(sde_type='vp', num_steps=1000, snr=0.16, n_corrector=1):
    """
    工厂函数：创建 Score SDE 采样器

    Args:
        sde_type: SDE 类型 ['vp', 'subvp', 've']
        num_steps: 采样步数
        snr: 信噪比
        n_corrector: 校正器步数

    Returns:
        sde, sampler
    """
    from diffusion.sde import VPSDE, SubVPSDE, VESDE

    if sde_type == 'vp':
        sde = VPSDE()
    elif sde_type == 'subvp':
        sde = SubVPSDE()
    elif sde_type == 've':
        sde = VESDE()
    else:
        raise ValueError(f"Unknown SDE type: {sde_type}")

    sampler = SDEPCSampler(sde, num_steps=num_steps, snr=snr, n_corrector=n_corrector)

    return sde, sampler


if __name__ == "__main__":
    from diffusion.sde import VPSDE

    sde = VPSDE()
    sampler = SDEPCSampler(sde, num_steps=100)

    print("SDE PC Sampler initialized")
    print(f"SDE type: VPSDE")
    print(f"Num steps: {sampler.num_steps}")
