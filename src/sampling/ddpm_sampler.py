"""
DDPM 采样器
"""
import torch
from tqdm import tqdm


class DDPMSampler:
    """
    DDPM 采样器
    支持多种采样变体
    """
    def __init__(self, scheduler):
        """
        Args:
            scheduler: DDPMScheduler 对象
        """
        self.scheduler = scheduler

    @torch.no_grad()
    def sample(self, model, shape, device, num_samples=1, progress=True,
               clip_denoised=True):
        """
        标准 DDPM 采样

        Args:
            model: U-Net 模型
            shape: 图像形状 (C, H, W)
            device: 设备
            num_samples: 生成样本数
            progress: 是否显示进度条
            clip_denoised: 是否裁剪去噪结果

        Returns:
            生成的图像
        """
        model.eval()

        # 从标准正态分布采样
        x = torch.randn(num_samples, *shape, device=device)

        indices = list(range(self.scheduler.num_timesteps))[::-1]
        if progress:
            indices = tqdm(indices, desc="Sampling", leave=False)

        for i in indices:
            t_batch = torch.full((num_samples,), i, device=device, dtype=torch.long)

            # 预测噪声
            predicted_noise = model(x, t_batch)

            # 计算模型预测的 x0
            alpha_cumprod_t = self.scheduler.alphas_cumprod[i].to(device)
            alpha_t = self.scheduler.alphas[i].to(device)

            x0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / \
                      torch.sqrt(alpha_cumprod_t)

            if clip_denoised:
                x0_pred = torch.clamp(x0_pred, -1, 1)

            # 计算后验均值
            beta_t = self.scheduler.betas[i].to(device)
            posterior_mean = (
                torch.sqrt(1.0 / alpha_t) *
                (x - (1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t) * predicted_noise)
            )

            # 采样
            if i == 0:
                x = posterior_mean
            else:
                posterior_variance = self.scheduler.posterior_variance[i].to(device)
                noise = torch.randn_like(x)
                x = posterior_mean + torch.sqrt(posterior_variance) * noise

        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, device, num_samples=1, ddim_steps=50,
                    eta=0.0, progress=True, clip_denoised=True):
        """
        DDIM 采样（加速采样）

        Args:
            model: U-Net 模型
            shape: 图像形状
            device: 设备
            num_samples: 样本数
            ddim_steps: DDIM 步数（少于原步数可加速）
            eta: DDIM 超参数（0=确定性，1=随机性）
            progress: 显示进度条
            clip_denoised: 裁剪结果

        Returns:
            生成的图像
        """
        model.eval()

        # 选择时间步
        step_ratio = self.scheduler.num_timesteps // ddim_steps
        ddim_timesteps = list(range(0, self.scheduler.num_timesteps, step_ratio))
        ddim_timesteps = ddim_timesteps[::-1]

        # 从标准正态分布采样
        x = torch.randn(num_samples, *shape, device=device)

        if progress:
            ddim_timesteps = tqdm(ddim_timesteps, desc="DDIM Sampling", leave=False)

        prev_t = -1
        for i in ddim_timesteps:
            t_batch = torch.full((num_samples,), i, device=device, dtype=torch.long)

            # 预测噪声
            predicted_noise = model(x, t_batch)

            # 计算当前和下一步的 alpha_cumprod
            alpha_cumprod_t = self.scheduler.alphas_cumprod[i].to(device)
            if prev_t >= 0:
                alpha_cumprod_prev_t = self.scheduler.alphas_cumprod[prev_t].to(device)
            else:
                alpha_cumprod_prev_t = torch.ones_like(alpha_cumprod_t)

            # 预测 x0
            x0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / \
                      torch.sqrt(alpha_cumprod_t)

            if clip_denoised:
                x0_pred = torch.clamp(x0_pred, -1, 1)

            # 计算方差
            sigma_t = eta * torch.sqrt((1 - alpha_cumprod_prev_t) / (1 - alpha_cumprod_t)) * \
                      torch.sqrt(1 - alpha_cumprod_t / alpha_cumprod_prev_t)

            # 方向指向 x0
            dir_xt = torch.sqrt(1 - alpha_cumprod_prev_t - sigma_t ** 2) * predicted_noise

            # 采样
            if prev_t < 0:
                x = x0_pred
            else:
                noise = torch.randn_like(x) if eta > 0 else 0
                x = x0_pred * torch.sqrt(alpha_cumprod_prev_t) + dir_xt + sigma_t * noise

            prev_t = i

        return x


if __name__ == "__main__":
    # 简单测试
    from diffusion.ddpm import DDPMScheduler

    scheduler = DDPMScheduler(num_timesteps=100)
    sampler = DDPMSampler(scheduler)

    print("DDPM Sampler initialized")
    print(f"Scheduler timesteps: {scheduler.num_timesteps}")
