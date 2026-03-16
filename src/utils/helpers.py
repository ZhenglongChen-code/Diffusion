"""
工具函数：数据加载、可视化、评估指标
"""
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ============ 数据加载 ============

def get_mnist_dataloader(batch_size=128, shuffle=True, data_dir='./mnist_dataset'):
    """
    获取 MNIST  DataLoader

    Args:
        batch_size: 批次大小
        shuffle: 是否打乱
        data_dir: 数据目录

    Returns:
        train_loader, test_loader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # 归一化到 [-1, 1]
    ])

    train_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, test_loader


def get_cifar10_dataloader(batch_size=128, shuffle=True, data_dir='./cifar10_dataset'):
    """
    获取 CIFAR-10 DataLoader

    Args:
        batch_size: 批次大小
        shuffle: 是否打乱
        data_dir: 数据目录

    Returns:
        train_loader, test_loader
    """
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # 归一化到 [-1, 1]
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, test_loader


# ============ 可视化 ============

def plot_samples(samples, title='Generated Samples', save_path=None, nrow=8):
    """
    可视化生成样本

    Args:
        samples: 样本张量 [N, C, H, W]
        title: 标题
        save_path: 保存路径
        nrow: 每行显示的样本数
    """
    samples = samples.detach().cpu()

    # 归一化到 [0, 1]
    samples = (samples + 1) / 2
    samples = torch.clamp(samples, 0, 1)

    n_samples = samples.shape[0]
    n_cols = min(nrow, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2))

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, ax in enumerate(axes.flat):
        if i < n_samples:
            img = samples[i]
            if img.shape[0] == 1:  # 灰度图
                ax.imshow(img[0], cmap='gray')
            else:  # RGB
                ax.imshow(img.permute(1, 2, 0))
        ax.axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.show()


def plot_diffusion_process(model, scheduler, x0, num_steps=5, device='cpu'):
    """
    可视化扩散过程（加噪）

    Args:
        model: U-Net 模型
        scheduler: 调度器
        x0: 原始图像
        num_steps: 显示的步数
        device: 设备
    """
    model.eval()

    # 选择均匀分布的时间步
    timesteps = torch.linspace(0, scheduler.num_timesteps - 1, num_steps, dtype=torch.long)

    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps * 2, 3))
    if num_steps == 1:
        axes = [axes]

    for i, t in enumerate(timesteps):
        t_batch = torch.tensor([t], device=device)
        xt = scheduler.q_sample(x0, t_batch)

        if i < len(axes):
            img = xt[0].detach().cpu()
            img = (img + 1) / 2
            img = torch.clamp(img, 0, 1)

            if img.shape[0] == 1:
                axes[i].imshow(img[0], cmap='gray')
            else:
                axes[i].imshow(img.permute(1, 2, 0))
            axes[i].set_title(f't={t.item()}')
            axes[i].axis('off')

    plt.suptitle('Diffusion Process (Forward)', fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_denoising_process(model, scheduler, shape, device='cpu', num_steps=5):
    """
    可视化去噪过程（反向生成）

    Args:
        model: U-Net 模型
        scheduler: 调度器
        shape: 图像形状
        device: 设备
        num_steps: 显示的步数
    """
    model.eval()

    # 从噪声开始
    x = torch.randn(1, *shape, device=device)

    # 选择要显示的时间步
    display_steps = list(range(0, scheduler.num_timesteps, scheduler.num_timesteps // num_steps))
    display_steps = display_steps[::-1]  # 从大到小

    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps * 2, 3))
    if num_steps == 1:
        axes = [axes]

    images = []

    for i in range(scheduler.num_timesteps - 1, -1, -1):
        t_batch = torch.tensor([i], device=device)

        # 预测噪声
        with torch.no_grad():
            predicted_noise = model(x, t_batch)

        # 计算 x0 预测
        alpha_cumprod_t = scheduler.alphas_cumprod[i].to(device)
        x0_pred = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / \
                  torch.sqrt(alpha_cumprod_t)

        # 保存要显示的图像
        if i in display_steps:
            images.append(x0_pred[0].detach().cpu().clone())

        # 反向采样一步
        alpha_t = scheduler.alphas[i].to(device)
        beta_t = scheduler.betas[i].to(device)

        posterior_mean = (
            torch.sqrt(1.0 / alpha_t) *
            (x - (1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t) * predicted_noise)
        )

        if i > 0:
            posterior_variance = scheduler.posterior_variance[i].to(device)
            noise = torch.randn_like(x)
            x = posterior_mean + torch.sqrt(posterior_variance) * noise
        else:
            x = posterior_mean

    for i, ax in enumerate(axes):
        if i < len(images):
            img = images[i]
            img = (img + 1) / 2
            img = torch.clamp(img, 0, 1)

            if img.shape[0] == 1:
                ax.imshow(img[0], cmap='gray')
            else:
                ax.imshow(img.permute(1, 2, 0))
            ax.set_title(f'Step {i}')
            ax.axis('off')

    plt.suptitle('Denoising Process (Reverse)', fontsize=14)
    plt.tight_layout()
    plt.show()


# ============ 评估指标 ============

@torch.no_grad()
def compute_inception_score(samples, splits=10, eps=1e-16):
    """
    计算 Inception Score (简化版，需要预训练的 Inception 网络)

    Args:
        samples: 生成的样本 [N, C, H, W]
        splits: 分组数
        eps: 数值稳定性

    Returns:
        IS 分数
    """
    # 注意：完整的 IS 需要预训练的 Inception 网络
    # 这里提供框架代码
    print("Inception Score 需要预训练的 Inception 网络")
    return None


@torch.no_grad()
def compute_fid(samples, real_data, eps=1e-6):
    """
    计算 FID (Fréchet Inception Distance) 的简化版

    Args:
        samples: 生成的样本
        real_data: 真实数据
        eps: 数值稳定性

    Returns:
        FID 分数
    """
    # 注意：完整的 FID 需要预训练的 Inception 网络提取特征
    # 这里提供框架代码
    print("FID 需要预训练的 Inception 网络提取特征")
    return None


def save_checkpoint(model, optimizer, epoch, path, **kwargs):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        **kwargs
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, path, device='cpu'):
    """加载检查点"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint.get('epoch', 0)
    print(f"Checkpoint loaded from {path}")
    return epoch


if __name__ == "__main__":
    # 测试数据加载
    train_loader, test_loader = get_mnist_dataloader(batch_size=64)
    print(f"MNIST train batches: {len(train_loader)}")
    print(f"MNIST test batches: {len(test_loader)}")

    train_loader, test_loader = get_cifar10_dataloader(batch_size=64)
    print(f"CIFAR-10 train batches: {len(train_loader)}")
    print(f"CIFAR-10 test batches: {len(test_loader)}")
