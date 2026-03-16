"""
简单测试脚本：验证 DDPM 在 MNIST 上的训练和生成

用法:
    python -m src.test_mnist
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import UNet
from src.diffusion import DDPMScheduler, DDPMLoss
from src.sampling import DDPMSampler
from src.utils import get_mnist_dataloader, plot_samples


def test_ddpm_mnist():
    """测试 DDPM 在 MNIST 上的完整流程"""
    print("=" * 50)
    print("DDPM MNIST 测试")
    print("=" * 50)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 加载数据
    print("\n加载 MNIST 数据集...")
    train_loader, _ = get_mnist_dataloader(batch_size=16)
    batch = next(iter(train_loader))
    x0, _ = batch
    print(f"数据形状：{x0.shape}")

    # 创建模型
    print("\n创建 U-Net 模型...")
    model = UNet(in_channels=1, out_channels=1, hidden_dim=64).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量：{num_params:,}")

    # 创建调度器
    print("\n创建 DDPM 调度器...")
    scheduler = DDPMScheduler(num_timesteps=100)
    sampler = DDPMSampler(scheduler)
    print(f"扩散步数：{scheduler.num_timesteps}")

    # 测试前向扩散
    print("\n测试前向扩散（加噪）...")
    x0_test = x0[:4].to(device)
    t_test = torch.tensor([0, 25, 50, 75])
    xt = scheduler.q_sample(x0_test, t_test)
    print(f"xt 形状：{xt.shape}")

    # 测试反向采样
    print("\n测试反向采样（生成）...")
    model.eval()
    with torch.no_grad():
        samples = sampler.sample(model, (1, 28, 28), device, num_samples=4, progress=False)
    print(f"生成样本形状：{samples.shape}")

    # 可视化
    print("\n可视化样本...")
    try:
        plot_samples(samples, title='Test Samples', save_path='./results/test_samples.png')
        print("样本已保存到 ./results/test_samples.png")
    except Exception as e:
        print(f"可视化失败：{e}")

    # 测试训练一步
    print("\n测试训练一步...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = DDPMLoss(scheduler)

    x0_batch = x0[:8].to(device)
    optimizer.zero_grad()
    loss = loss_fn(model, x0_batch)
    loss.backward()
    optimizer.step()
    print(f"初始损失：{loss.item():.4f}")

    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
    print("\n运行完整训练:")
    print("  python experiments/train_mnist.py --method ddpm")


if __name__ == '__main__':
    test_ddpm_mnist()
