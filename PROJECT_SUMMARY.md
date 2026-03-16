# 扩散模型项目 - 完成总结

## 项目结构已创建完成

```
Diffusion/
├── README.md                      # 项目介绍
├── QUICKSTART.md                  # 快速开始指南
├── LEARNING_GUIDELINE.md          # 学习大纲
├── requirements.txt               # 依赖包
├── settings.json                  # 配置文件
│
├── configs/                       # YAML 配置文件
│   ├── mnist_ddpm.yaml
│   ├── mnist_improved_ddpm.yaml
│   ├── mnist_sde.yaml
│   ├── cifar10_ddpm.yaml
│   ├── cifar10_improved_ddpm.yaml
│   └── cifar10_sde.yaml
│
├── src/                           # 源代码
│   ├── models/                    # 网络模型
│   │   ├── unet.py                # U-Net (MNIST)
│   │   ├── unet_cifar.py          # U-Net (CIFAR-10)
│   │   └── ncsnpp.py              # NCSN++ (Score SDE)
│   ├── diffusion/                 # 扩散过程核心
│   │   ├── ddpm.py                # DDPM 调度器和损失
│   │   ├── improved_ddpm.py       # Improved DDPM
│   │   └── sde.py                 # Score SDE (VP/VE SDE)
│   ├── sampling/                  # 采样器
│   │   ├── ddpm_sampler.py        # DDPM/DDIM 采样
│   │   └── pc_sampler.py          # Predictor-Corrector 采样
│   ├── utils/                     # 工具函数
│   │   └── helpers.py             # 数据加载、可视化等
│   └── test_mnist.py              # 测试脚本
│
├── experiments/                   # 训练脚本
│   ├── train_mnist.py             # MNIST 训练 (支持三种方法)
│   └── train_cifar10.py           # CIFAR-10 训练
│
├── notebooks/                     # Jupyter 笔记本 (待创建)
├── results/                       # 生成结果
├── checkpoints/                   # 模型权重
├── mnist_dataset/                 # MNIST 数据缓存
└── cifar10_dataset/               # CIFAR-10 数据缓存
```

---

## 三种实现方法

### 1. DDPM (Denoising Diffusion Probabilistic Models)
- **论文**: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **核心思想**: 离散时间马尔可夫链，变分下界训练
- **实现文件**: `src/diffusion/ddpm.py`
- **特点**:
  - 线性噪声调度
  - 固定方差
  - 逐步去噪采样

### 2. Improved DDPM
- **论文**: [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672)
- **核心改进**:
  - 余弦噪声调度（更平滑）
  - 可学习方差
  - KL 散度损失选项
- **实现文件**: `src/diffusion/improved_ddpm.py`

### 3. Score SDE
- **论文**: [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456)
- **核心思想**: 连续时间 SDE 框架，统一 DDPM 和 SMLD
- **实现文件**: `src/diffusion/sde.py`
- **特点**:
  - VP/VE/SubVP 三种 SDE
  - Predictor-Corrector 采样
  - 概率流 ODE

---

## 两个数据集

### MNIST 手写数字
| 属性 | 值 |
|------|-----|
| 图像尺寸 | 28x28 |
| 通道数 | 1 (灰度) |
| 类别数 | 10 (0-9) |
| 训练样本 | 60,000 |
| 复杂度 | 低，适合入门 |

### CIFAR-10 彩色自然图像
| 属性 | 值 |
|------|-----|
| 图像尺寸 | 32x32 |
| 通道数 | 3 (RGB) |
| 类别数 | 10 (飞机、汽车、鸟、猫等) |
| 训练样本 | 50,000 |
| 复杂度 | 中等，色彩丰富 |

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 测试运行
```bash
python src/test_mnist.py
```

### 3. 训练模型

**MNIST + DDPM (推荐入门)**
```bash
python experiments/train_mnist.py --method ddpm --num-epochs 50
```

**MNIST + Improved DDPM**
```bash
python experiments/train_mnist.py --method improved_ddpm --num-epochs 100
```

**MNIST + Score SDE**
```bash
python experiments/train_mnist.py --method sde --num-epochs 100
```

**CIFAR-10 + DDPM**
```bash
python experiments/train_cifar10.py --method ddpm --num-epochs 200
```

---

## 预期输出

训练过程中会自动保存：
1. **生成样本**: `results/{dataset}_{method}/samples/`
2. **模型检查点**: `checkpoints/{dataset}_{method}/`

---

## 学习建议

1. **先运行测试**: `python src/test_mnist.py` 验证环境
2. **从简单开始**: MNIST + DDPM 是最简单的组合
3. **观察过程**: 查看生成的样本图片，理解扩散过程
4. **阅读代码**: 从 `ddpm.py` 开始，理解核心逻辑
5. **逐步深入**: DDPM → Improved DDPM → Score SDE

---

## 参考资源

### 论文
1. Ho et al. DDPM (2020) - https://arxiv.org/abs/2006.11239
2. Nichol & Dhariwal. Improved DDPM (2021) - https://arxiv.org/abs/2102.09672
3. Song et al. Score SDE (2021) - https://arxiv.org/abs/2011.13456

### 代码参考
- [DDPM 官方代码](https://github.com/hojonathanho/diffusion)
- [Improved DDPM 官方代码](https://github.com/openai/improved-diffusion)
- [Score SDE 官方代码](https://github.com/yang-song/score_sde_pytorch)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

---

祝你学习顺利！有任何问题随时询问。
