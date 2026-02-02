"""
Download and prepare CIFAR-10 dataset for training.
Uses torchvision's built-in CIFAR-10; optionally saves to a specified directory.
"""

import argparse
import os

from torchvision import datasets
from torchvision import transforms


def get_cifar10_transform(is_training: bool):
    """Standard CIFAR-10 preprocessing (normalization only for test)."""
    # CIFAR-10 channel-wise mean and std
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    if is_training:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def main():
    parser = argparse.ArgumentParser(description="Download CIFAR-10")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/cifar10",
        help="Directory to save CIFAR-10 data",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Also prepare training split (downloads full dataset)",
    )
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    # Download train split (required for full dataset)
    _ = datasets.CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    # Download test split
    _ = datasets.CIFAR10(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    print(f"CIFAR-10 downloaded to {os.path.abspath(args.data_dir)}")


if __name__ == "__main__":
    main()
