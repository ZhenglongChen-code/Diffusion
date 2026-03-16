# 扩散模型快速开始指南

本指南帮助你快速上手扩散模型的训练和生成。

---

## 1. 环境安装

### 依赖要求
- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+

### 安装命令

```bash
cd /Users/czl/VibeCoding/Diffusion
pip install -r requirements.txt
```

### 验证安装

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import torchvision; print(f'Torchvision {torchvision.__version__}')"
```

---

## 2. 项目结构

```
Diffusion/
├── src/                      # 源代码
│   ├── models/               # 网络模型
│   │   ├── unet.py           # U-Net (MNIST)
│   │   ├── unet_cifar.py     # U-Net (CIFAR-10)
│   │   └── ncsnpp.py         # NCSN++ (Score SDE)
│   ├── diffusion/            # 扩散过程
│   │   ├── ddpm.py           # DDPM
│   │   ├── improved_ddpm.py  # Improved DDPM
│   │   └── sde.py            # Score SDE
│   ├── sampling/             # 采样器
│   │   ├── ddpm_sampler.py
│   │   └── pc_sampler.py
│   └── utils/                # 工具函数
├── experiments/              # 训练脚本
│   ├── train_mnist.py
│   └── train_cifar10.py
├── configs/                  # 配置文件
├── results/                  # 生成结果
└── checkpoints/              # 模型权重
```

---

## 3. 快速训练

### MNIST 手写数字生成

#### DDPM
```bash
# 进入实验目录
cd experiments

# 训练 DDPM (推荐先试这个，最简单)
python train_mnist.py --method ddpm --batch-size 128 --num-epochs 50 --lr 0.0001
```

#### Improved DDPM
```bash
python train_mnist.py --method improved_ddpm --batch-size 128 --num-epochs 100 --lr 0.00005 --hidden-dim 128
```

#### Score SDE
```bash
python train_mnist.py --method sde --batch-size 128 --num-epochs 100 --lr 0.0001 --hidden-dim 128
```

### CIFAR-10 彩色图像生成

#### DDPM
```bash
cd experiments

# 训练 DDPM on CIFAR-10
python train_cifar10.py --method ddpm --batch-size 128 --num-epochs 200 --lr 0.00002 --hidden-dim 128
```

#### Improved DDPM
```bash
python train_cifar10.py --method improved_ddpm --batch-size 128 --num-epochs 300 --lr 0.00001 --hidden-dim 192
```

#### Score SDE
```bash
python train_cifar10.py --method sde --batch-size 128 --num-epochs 300 --lr 0.00002 --hidden-dim 192
```

---

## 4. 预期训练时间

| 数据集 | 方法 | CPU 时间 | GPU 时间 |
|--------|------|----------|----------|
| MNIST | DDPM | ~2 小时 | ~15 分钟 |
| MNIST | Improved DDPM | ~3 小时 | ~20 分钟 |
| MNIST | Score SDE | ~2.5 小时 | ~20 分钟 |
| CIFAR-10 | DDPM | ~8 小时 | ~1 小时 |
| CIFAR-10 | Improved DDPM | ~10 小时 | ~1.5 小时 |
| CIFAR-10 | Score SDE | ~12 小时 | ~2 小时 |

**注意**: 以上时间基于以下配置：
- CPU: Intel i7, 8 cores
- GPU: NVIDIA RTX 3080

---

## 5. 生成结果

训练过程中，生成的样本会自动保存到 `results/` 目录：

```
results/
├── mnist_ddpm/
│   └── samples/
│       ├── samples_epoch10.png
│       ├── samples_epoch20.png
│       └── ...
└── cifar10_ddpm/
    └── samples/
        ├── samples_epoch10.png
        └── ...
```

模型检查点保存在 `checkpoints/` 目录：

```
checkpoints/
├── mnist_ddpm/
│   ├── best_checkpoint.pt
│   └── checkpoint_epoch20.pt
└── ...
```

---

## 6. 使用 Jupyter Notebook

如果你想交互式学习，可以使用提供的 Jupyter Notebook：

```bash
# 安装 jupyter
pip install jupyterlab

# 启动
jupyter lab notebooks/
```

推荐学习顺序：
1. `notebooks/01_ddpm_mnist.ipynb` - DDPM 基础
2. `notebooks/02_improved_ddpm_mnist.ipynb` - Improved DDPM
3. `notebooks/03_sde_mnist.ipynb` - Score SDE
4. `notebooks/04_ddpm_cifar10.ipynb` - CIFAR-10 实验

---

## 7. 常见问题

### Q: 训练太慢了怎么办？
A: 尝试以下方法：
- 使用 GPU 训练（`--device cuda`）
- 减小模型尺寸（`--hidden-dim 64`）
- 减少训练轮数（`--num-epochs 20`）先测试

### Q: 生成质量不好怎么办？
A:
- 增加训练轮数
- 增大模型尺寸
- 使用余弦噪声调度（Improved DDPM）
- 增加采样步数

### Q: CUDA 内存不足怎么办？
A:
- 减小 batch size（`--batch-size 32` 或 `16`）
- 使用 CPU 训练（`--device cpu`，但会很慢）

---

## 8. 下一步

训练完成后，你可以：
1. 阅读源码理解实现细节
2. 修改超参数进行实验
3. 尝试其他数据集（如 Fashion-MNIST, CelebA）
4. 学习更高级的技术（如 Latent Diffusion, ControlNet）

祝你学习愉快！
