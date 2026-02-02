"""
Compute similarity metrics between clean and corrupted attribution maps.
Also logs model accuracy under corruption as a robustness control.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ResNet18
from utils.metrics import cosine_similarity, pixel_correlation

# Must match training preprocessing
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# CIFAR-10-C: 10k images per severity, 5 severities per corruption
IMAGES_PER_SEVERITY = 10000


def load_attribution(path):
    """Load attribution from .npy file."""
    return np.load(path)


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def load_cifar10c_images(cifar10c_dir, corruption, severity, indices):
    """
    Load a batch of CIFAR-10-C images for the given indices.
    Expects {corruption}.npy with shape (50000, 32, 32, 3).
    """
    path = os.path.join(cifar10c_dir, f"{corruption}.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CIFAR-10-C file not found: {path}")
    data = np.load(path, mmap_mode="r")
    start = (severity - 1) * IMAGES_PER_SEVERITY
    idx_array = start + np.array(indices, dtype=np.int64)
    imgs = data[idx_array]  # (N, 32, 32, 3), uint8
    return imgs


def compute_accuracy(model, images, labels, device, batch_size):
    """
    Compute accuracy for a set of preprocessed images and labels.
    images: torch.Tensor (N, C, H, W)
    labels: torch.Tensor (N,)
    """
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate attribution stability (clean vs corrupted)")
    parser.add_argument("--attribution_dir", type=str, default="./attributions",
                        help="Directory containing clean/ and corrupted/ subdirs")
    parser.add_argument("--output_csv", type=str, default="./results/stability_results.csv",
                        help="Path to save aggregated results CSV")
    parser.add_argument("--num_images", type=int, default=None,
                        help="Number of images to evaluate (default: all available)")
    parser.add_argument("--corruptions", type=str, nargs="+", default=None,
                        help="Corruption types to evaluate (default: all under attribution_dir/corrupted/)")
    parser.add_argument("--severity", type=int, default=5,
                        help="Severity level subfolder under each corruption")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint (for accuracy control)")
    parser.add_argument("--data_dir", type=str, default="./data/cifar10",
                        help="CIFAR-10 data directory (for clean accuracy)")
    parser.add_argument("--cifar10c_dir", type=str, default="./data/cifar10c/CIFAR-10-C",
                        help="Path to extracted CIFAR-10-C directory (containing .npy files)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for accuracy computation")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Load model for accuracy computation
    model = ResNet18().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    clean_dir = os.path.join(args.attribution_dir, "clean")
    corrupted_dir = os.path.join(args.attribution_dir, "corrupted")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"Clean attribution dir not found: {clean_dir}")
    if not os.path.isdir(corrupted_dir):
        raise FileNotFoundError(f"Corrupted attribution dir not found: {corrupted_dir}")

    # List available clean indices
    clean_files = sorted([f for f in os.listdir(clean_dir) if f.endswith(".npy")])
    indices = [int(os.path.splitext(f)[0]) for f in clean_files]
    if args.num_images is not None:
        indices = indices[: args.num_images]
    if not indices:
        raise ValueError("No clean attribution .npy files found.")

    if args.corruptions is None:
        args.corruptions = [d for d in os.listdir(corrupted_dir)
                            if os.path.isdir(os.path.join(corrupted_dir, d))]

    # Load clean labels for accuracy computation
    test_dataset = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=get_transform())
    labels_all = np.array(test_dataset.targets, dtype=np.int64)

    rows = []
    for corruption in args.corruptions:
        severity_dir = os.path.join(corrupted_dir, corruption, str(args.severity))
        if not os.path.isdir(severity_dir):
            print(f"Skipping {corruption} (no dir {severity_dir})")
            continue

        valid_indices = []
        cos_sims = []
        correlations = []
        for idx in indices:
            clean_path = os.path.join(clean_dir, f"{idx:05d}.npy")
            corrupt_path = os.path.join(severity_dir, f"{idx:05d}.npy")
            if not os.path.isfile(clean_path) or not os.path.isfile(corrupt_path):
                continue
            clean_attr = load_attribution(clean_path)
            corrupt_attr = load_attribution(corrupt_path)
            cos_sims.append(cosine_similarity(clean_attr, corrupt_attr))
            correlations.append(pixel_correlation(clean_attr, corrupt_attr))
            valid_indices.append(idx)

        if not cos_sims:
            continue

        # Clean accuracy on the same indices
        clean_subset = Subset(test_dataset, valid_indices)
        clean_loader = DataLoader(clean_subset, batch_size=args.batch_size, shuffle=False)
        clean_correct = 0
        clean_total = 0
        with torch.no_grad():
            for x, y in clean_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                clean_correct += (preds == y).sum().item()
                clean_total += y.size(0)
        clean_accuracy = clean_correct / clean_total if clean_total > 0 else 0.0

        # Corrupted accuracy on the same indices
        images_np = load_cifar10c_images(args.cifar10c_dir, corruption, args.severity, valid_indices)
        images = torch.from_numpy(images_np).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
        images = (images - mean) / std
        labels = torch.from_numpy(labels_all[valid_indices])
        corruption_accuracy = compute_accuracy(model, images, labels, device, args.batch_size)

        rows.append({
            "corruption": corruption,
            "severity": args.severity,
            "num_images": len(valid_indices),
            "cosine_similarity_mean": np.mean(cos_sims),
            "cosine_similarity_std": np.std(cos_sims),
            "pixel_correlation_mean": np.mean(correlations),
            "pixel_correlation_std": np.std(correlations),
            "clean_accuracy": clean_accuracy,
            "corruption_accuracy": corruption_accuracy,
            "accuracy_drop": clean_accuracy - corruption_accuracy,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Results saved to {os.path.abspath(args.output_csv)}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
