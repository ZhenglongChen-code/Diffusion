"""
CIFAR-10 训练脚本
支持 DDPM, Improved DDPM, Score SDE 三种方法
"""
import os
import sys
import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import UNetCIFAR, NCSNPP
from src.diffusion import DDPMScheduler, ImprovedDDPMScheduler, VPSDE
from src.diffusion import DDPMLoss, ImprovedDDPMLoss, ScoreSDELoss
from src.sampling import DDPMSampler, SDEPCSampler
from src.utils import (
    get_cifar10_dataloader, plot_samples,
    save_checkpoint
)


def parse_args():
    parser = argparse.ArgumentParser(description='Train diffusion models on CIFAR-10')

    parser.add_argument('--method', type=str, default='ddpm',
                        choices=['ddpm', 'improved_ddpm', 'sde'],
                        help='训练方法')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--num-timesteps', type=int, default=1000)
    parser.add_argument('--log-dir', type=str, default='./results/cifar10')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints/cifar10')
    parser.add_argument('--sample-interval', type=int, default=10)
    parser.add_argument('--checkpoint-interval', type=int, default=20)

    return parser.parse_args()


def train_ddpm(model, train_loader, scheduler, sampler, device, args):
    """训练 DDPM on CIFAR-10"""
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    loss_fn = DDPMLoss(scheduler)

    model_dir = Path(args.checkpoint_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = Path(args.log_dir) / 'samples'
    sample_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float('inf')

    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}')
        for batch in pbar:
            x0, _ = batch
            x0 = x0.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model, x0)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        lr_scheduler.step()

        print(f'Epoch {epoch+1}: Average Loss = {avg_loss:.4f}')

        if (epoch + 1) % args.sample_interval == 0:
            model.eval()
            samples = sampler.sample(model, (3, 32, 32), device, num_samples=64)
            plot_samples(samples, title=f'CIFAR-10 DDPM Epoch {epoch+1}',
                        save_path=str(sample_dir / f'samples_epoch{epoch+1}.png'),
                        nrow=8)
            model.train()

        if (epoch + 1) % args.checkpoint_interval == 0 or avg_loss < best_loss:
            save_checkpoint(model, optimizer, epoch,
                          str(model_dir / f'checkpoint_epoch{epoch+1}.pt'),
                          loss=avg_loss)
            if avg_loss < best_loss:
                best_loss = avg_loss
                save_checkpoint(model, optimizer, epoch,
                              str(model_dir / 'best_checkpoint.pt'),
                              loss=avg_loss)


def train_improved_ddpm(model, train_loader, scheduler, device, args):
    """训练 Improved DDPM on CIFAR-10"""
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    loss_fn = ImprovedDDPMLoss(scheduler)

    model_dir = Path(args.checkpoint_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = Path(args.log_dir) / 'samples'
    sample_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float('inf')

    for epoch in range(args.num_epochs):
        model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}')
        for batch in pbar:
            x0, _ = batch
            x0 = x0.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model, x0)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        lr_scheduler.step()

        print(f'Epoch {epoch+1}: Average Loss = {avg_loss:.4f}')

        if (epoch + 1) % args.sample_interval == 0:
            model.eval()
            x = torch.randn(64, 3, 32, 32, device=device)
            for t in reversed(range(scheduler.num_timesteps)):
                t_batch = torch.full((64,), t, device=device)
                x, _ = scheduler.p_sample(model, x, t_batch)

            plot_samples(samples, title=f'CIFAR-10 Improved DDPM Epoch {epoch+1}',
                        save_path=str(sample_dir / f'samples_epoch{epoch+1}.png'),
                        nrow=8)
            model.train()

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(model, optimizer, epoch,
                          str(model_dir / 'best_checkpoint.pt'),
                          loss=avg_loss)


def train_sde(score_model, train_loader, sde, device, args):
    """训练 Score SDE on CIFAR-10"""
    optimizer = AdamW(score_model.parameters(), lr=args.lr, weight_decay=1e-4)
    lr_scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    loss_fn = ScoreSDELoss(sde, continuous=True)

    model_dir = Path(args.checkpoint_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = Path(args.log_dir) / 'samples'
    sample_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float('inf')

    for epoch in range(args.num_epochs):
        score_model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}')
        for batch in pbar:
            x0, _ = batch
            x0 = x0.to(device)

            optimizer.zero_grad()
            loss = loss_fn.compute_loss(score_model, x0)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(score_model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        lr_scheduler.step()

        print(f'Epoch {epoch+1}: Average Loss = {avg_loss:.4f}')

        if (epoch + 1) % args.sample_interval == 0:
            score_model.eval()
            sampler = SDEPCSampler(sde, num_steps=500)
            samples = sampler.sample(score_model, (3, 32, 32), device, num_samples=64)
            plot_samples(samples, title=f'CIFAR-10 Score SDE Epoch {epoch+1}',
                        save_path=str(sample_dir / f'samples_epoch{epoch+1}.png'),
                        nrow=8)
            score_model.train()

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(score_model, optimizer, epoch,
                          str(model_dir / 'best_checkpoint.pt'),
                          loss=avg_loss)


def main():
    args = parse_args()
    print(f"Training method: {args.method}")
    print(f"Device: {args.device}")

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    device = torch.device(args.device)

    # 加载 CIFAR-10
    print("Loading CIFAR-10 dataset...")
    train_loader, _ = get_cifar10_dataloader(batch_size=args.batch_size)
    print(f"Training batches: {len(train_loader)}")

    if args.method == 'ddpm':
        print("Creating DDPM model...")
        model = UNetCIFAR(in_channels=3, out_channels=3, hidden_dim=args.hidden_dim).to(device)
        scheduler = DDPMScheduler(num_timesteps=args.num_timesteps)
        sampler = DDPMSampler(scheduler)
        train_ddpm(model, train_loader, scheduler, sampler, device, args)

    elif args.method == 'improved_ddpm':
        print("Creating Improved DDPM model...")
        model = UNetCIFAR(in_channels=3, out_channels=3, hidden_dim=args.hidden_dim).to(device)
        scheduler = ImprovedDDPMScheduler(num_timesteps=args.num_timesteps, beta_schedule='cosine')
        train_improved_ddpm(model, train_loader, scheduler, device, args)

    elif args.method == 'sde':
        print("Creating Score SDE model...")
        score_model = NCSNPP(in_channels=3, out_channels=3, num_filters=args.hidden_dim).to(device)
        sde = VPSDE()
        train_sde(score_model, train_loader, sde, device, args)


if __name__ == '__main__':
    main()
