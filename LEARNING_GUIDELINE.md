# 扩散模型学习大纲

## 项目概述

本项目旨在通过阅读和实现经典扩散模型代码，系统学习扩散模型的理论基础和实践方法。使用公开数据集（MNIST/CIFAR-10），适合入门学习。

---

## 第一阶段：数学基础与理论准备（1-2 周）

### 1.1 概率论基础
- [ ] 高斯分布与马尔可夫链
- [ ] 贝叶斯定理与后验分布
- [ ] 随机变量变换
- [ ]  KL 散度与最大似然估计

### 1.2 深度学习基础
- [ ] 自编码器（Autoencoder）
- [ ] 变分自编码器（VAE）
- [ ] U-Net 网络结构
- [ ] 残差网络（ResNet）

### 1.3 扩散模型核心概念
- [ ] 前向扩散过程（加噪）
- [ ] 反向扩散过程（去噪）
- [ ] 分数匹配（Score Matching）
- [ ] 去噪分数匹配（Denoising Score Matching）

---

## 第二阶段：DDPM 系列学习（2-3 周）

### 2.1 经典论文阅读
- [ ] **DDPM** (NeurIPS 2020): "Denoising Diffusion Probabilistic Models"
  - 作者：Jonathan Ho et al.
  - 核心贡献：建立了扩散模型与去噪得分匹配的联系
  - [官方代码](https://github.com/hojonathanho/diffusion)

- [ ] **Improved DDPM** (2021): "Improved Denoising Diffusion Probabilistic Models"
  - 作者：Nichol & Dhariwal
  - 核心贡献：改进采样方法和训练目标
  - [代码库](https://github.com/openai/improved-diffusion)

### 2.2 代码学习目标
- [ ] 理解前向过程的噪声调度（noise schedule）
- [ ] 理解反向过程的 U-Net 预测
- [ ] 实现简单的扩散循环
- [ ] 理解采样过程（DDPM sampler）

### 2.3 实践项目
- [ ] 在 MNIST 上训练基础 DDPM
- [ ] 可视化扩散和去噪过程
- [ ] 尝试不同的噪声调度策略

---

## 第三阶段：基于 SDE 的扩散模型（2-3 周）

### 3.1 随机微分方程基础
- [ ] SDE 基本概念（Ito 积分、漂移项、扩散项）
- [ ] 正向 SDE 与反向 SDE
- [ ] 概率流 ODE（Probability Flow ODE）
- [ ] Fokker-Planck 方程

### 3.2 经典论文阅读
- [ ] **Score SDE** (ICML 2021): "Score-Based Generative Modeling through Stochastic Differential Equations"
  - 作者：Yang Song et al.
  - 核心贡献：用 SDE 统一框架描述扩散模型
  - [官方代码](https://github.com/yang-song/score_sde_pytorch)

- [ ] **DDIM** (2021): "Denoising Diffusion Implicit Models"
  - 作者：Song et al.
  - 核心贡献：非马尔可夫视角，加速采样
  - [代码库](https://github.com/ermongroup/ddim)

### 3.3 代码学习目标
- [ ] 理解连续时间扩散过程
- [ ] 理解得分函数与 SDE 的关系
- [ ] 理解预测器 - 校正器（Predictor-Corrector）采样
- [ ] 理解概率流 ODE 采样

### 3.4 实践项目
- [ ] 实现 Ornstein-Uhlenbeck SDE 模拟
- [ ] 在 CIFAR-10 上训练 Score SDE 模型
- [ ] 比较不同采样方法的效果

---

## 第四阶段：进阶主题（2-3 周）

### 4.1 加速采样方法
- [ ] DDIM 采样
- [ ] DPM-Solver
- [ ] Progressive Distillation

### 4.2 条件扩散模型
- [ ] Classifier Guidance
- [ ] Classifier-Free Guidance
- [ ] 文本条件扩散（为理解 Stable Diffusion 做准备）

### 4.3 潜空间扩散
- [ ] VAE 潜空间
- [ ] **Stable Diffusion** (2022): "High-Resolution Image Synthesis with Latent Diffusion Models"
  - [代码库](https://github.com/CompVis/stable-diffusion)

---

## 推荐学习资源

### 论文清单（必读）
1. Ho et al. DDPM (2020) - [arXiv](https://arxiv.org/abs/2006.11239)
2. Song et al. Score SDE (2021) - [arXiv](https://arxiv.org/abs/2011.13456)
3. Song et al. DDIM (2020) - [arXiv](https://arxiv.org/abs/2010.02502)
4. Rombach et al. Stable Diffusion (2022) - [arXiv](https://arxiv.org/abs/2112.10752)

### 教程与博客
- [Lilian Weng 博客：扩散模型](https://lilianweng.github.io/)
- [Hugging Face 扩散模型课程](https://huggingface.co/learn/diffusion-course)
- [The Annotated DDPM](https://github.com/annotated-code/annotated-DDPM)

### 代码参考
- [Hugging Face diffusers 库](https://github.com/huggingface/diffusers)
- [Katherine Crowson 的实现](https://github.com/crowsonkb)
- [Phil Wang 的实现](https://github.com/lucidrains/denoising-diffusion-pytorch)

---

## 项目结构建议

```
Diffusion/
├── LEARNING_GUIDELINE.md    # 本文件
├── settings.json            # 配置文件
├── notebooks/               # Jupyter 笔记本（实验与可视化）
│   ├── 01_math_basics.ipynb
│   ├── 02_ddpm_from_scratch.ipynb
│   └── 03_sde_diffusion.ipynb
├── src/                     # 源代码
│   ├── models/              # 网络模型（U-Net 等）
│   ├── diffusion/           # 扩散过程核心代码
│   ├── sampling/            # 采样器实现
│   └── utils/               # 工具函数
├── experiments/             # 实验脚本
└── results/                 # 实验结果与可视化
```

---

## 学习建议

1. **先理解数学直觉，再深入公式推导**：扩散模型的核心思想相对直观，不要被公式吓到
2. **边学边实现**：每个概念理解后，尝试用代码实现
3. **可视化是关键**：扩散过程、噪声调度、生成结果都要可视化
4. **从简单开始**：先在 MNIST 上跑通，再尝试 CIFAR-10
5. **阅读注释代码**：参考有详细注释的开源实现

---

## 下一步

1. 确认学习大纲是否符合你的需求
2. 选择起始点（建议从 DDPM 开始）
3. 搭建开发环境（PyTorch + 必要的库）
4. 开始第一个笔记本：数学基础复习

祝你学习顺利！有任何问题随时询问。
