# 扩散模型学习项目

本项目实现了三种经典的扩散模型方法，并在 MNIST 和 CIFAR-10 两个数据集上进行训练和生成实验。

## 项目结构

```
Diffusion/
├── README.md                 # 本文件
├── LEARNING_GUIDELINE.md     # 学习大纲
├── requirements.txt          # 依赖包
├── configs/                  # 配置文件
│   ├── mnist_ddpm.yaml
│   ├── mnist_improved_ddpm.yaml
│   ├── mnist_sde.yaml
│   ├── cifar10_ddpm.yaml
│   ├── cifar10_improved_ddpm.yaml
│   └── cifar10_sde.yaml
├── src/                      # 源代码
│   ├── models/               # 网络模型
│   │   ├── unet.py           # U-Net 架构（MNIST）
│   │   ├── unet_cifar.py     # U-Net 架构（CIFAR-10）
│   │   └── ncsnpp.py         # NCSN++（Score SDE 用）
│   ├── diffusion/            # 扩散过程核心
│   │   ├── ddpm.py           # DDPM 前向/反向过程
│   │   ├── improved_ddpm.py  # Improved DDPM
│   │   └── sde.py            # Score SDE
│   ├── sampling/             # 采样器
│   │   ├── ddpm_sampler.py
│   │   ├── improved_sampler.py
│   │   └── pc_sampler.py     # Predictor-Corrector (SDE)
│   └── utils/                # 工具函数
│       ├── data.py           # 数据加载
│       ├── visualization.py  # 可视化
│       └── metrics.py        # 评估指标
├── experiments/              # 训练脚本
│   ├── train_mnist.py
│   └── train_cifar10.py
├── notebooks/                # Jupyter 笔记本
│   ├── 01_ddpm_mnist.ipynb
│   ├── 02_improved_ddpm_mnist.ipynb
│   ├── 03_sde_mnist.ipynb
│   ├── 04_ddpm_cifar10.ipynb
│   ├── 05_improved_ddpm_cifar10.ipynb
│   └── 06_sde_cifar10.ipynb
├── results/                  # 生成结果
├── checkpoints/              # 模型权重
└── mnist_dataset/            # MNIST 数据缓存
└── cifar10_dataset/          # CIFAR-10 数据缓存
```

## 三种实现方法

### 1. DDPM (Denoising Diffusion Probabilistic Models)
- 论文：[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- 核心：离散时间马尔可夫链，变分下界训练
- 采样：逐步去噪

### 2. Improved DDPM
- 论文：[Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672)
- 改进：学习方差、余弦噪声调度、重要性采样
- 更高质量的生成效果

### 3. Score SDE
- 论文：[Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456)
- 核心：连续时间 SDE 框架，得分匹配
- 采样：预测器 - 校正器 (PC) 或概率流 ODE

## 数据集

| 数据集 | 图像尺寸 | 通道数 | 类别数 | 训练样本 |
|--------|----------|--------|--------|----------|
| MNIST | 28x28 | 1 (灰度) | 10 | 60,000 |
| CIFAR-10 | 32x32 | 3 (RGB) | 10 | 50,000 |

## 快速开始

### 环境安装

```bash
pip install -r requirements.txt
```

### 训练模型

```bash
# MNIST + DDPM
python experiments/train_mnist.py --method ddpm

# MNIST + Improved DDPM
python experiments/train_mnist.py --method improved_ddpm

# MNIST + Score SDE
python experiments/train_mnist.py --method sde

# CIFAR-10 + DDPM
python experiments/train_cifar10.py --method ddpm

# CIFAR-10 + Improved DDPM
python experiments/train_cifar10.py --method improved_ddpm

# CIFAR-10 + Score SDE
python experiments/train_cifar10.py --method sde
```

## 预期训练时间

| 方法 | MNIST | CIFAR-10 |
|------|-------|----------|
| DDPM | ~30 分钟 (CPU) / ~10 分钟 (GPU) | ~1 小时 (GPU) |
| Improved DDPM | ~45 分钟 (GPU) | ~1.5 小时 (GPU) |
| Score SDE | ~40 分钟 (GPU) | ~2 小时 (GPU) |

## 参考资源

- [DDPM 官方代码](https://github.com/hojonathanho/diffusion)
- [Improved DDPM 官方代码](https://github.com/openai/improved-diffusion)
- [Score SDE 官方代码](https://github.com/yang-song/score_sde_pytorch)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
