"""
Train ResNet-18 on CIFAR-10 and save model checkpoint.
Uses standard preprocessing (normalization + augmentation for train).
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Add project root for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ResNet18

# CIFAR-10 channel-wise mean and std (standard preprocessing)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-18 on CIFAR-10")
    parser.add_argument("--data_dir", type=str, default="./data/cifar10", help="CIFAR-10 data directory")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save checkpoint")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu); default: auto")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    train_dataset = datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=get_train_transform(),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    model = ResNet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4,
    )
    # Cosine / step decay: reduce at 50 and 75 epochs (common for CIFAR)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50, 75], gamma=0.1)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        scheduler.step()
        print(f"Epoch {epoch + 1}/{args.epochs} Loss: {running_loss / len(train_loader):.4f} Acc: {100.0 * correct / total:.2f}%")

    checkpoint_path = os.path.join(args.save_dir, "resnet18_cifar10.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": args.epochs - 1,
    }, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    main()
