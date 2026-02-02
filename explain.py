"""
Load trained model and generate Integrated Gradients explanations on clean and CIFAR-10-C images.
Saves attribution maps to disk for later stability evaluation.
"""

import argparse
import os
import sys

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ResNet18
from utils.attribution import get_integrated_gradients, compute_attribution
from utils.visualization import save_attribution_heatmap

# Must match training preprocessing
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# CIFAR-10-C: 10k images per severity, 5 severities per corruption
IMAGES_PER_SEVERITY = 10000


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def load_cifar10c_image(cifar10c_dir, corruption, severity, index):
    """
    Load a single CIFAR-10-C image. File is {corruption}.npy with shape (50000, 32, 32, 3).
    Severity 1..5 maps to slices 0:10000, 10000:20000, ...
    """
    path = os.path.join(cifar10c_dir, f"{corruption}.npy")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"CIFAR-10-C file not found: {path}")
    data = np.load(path)
    # data shape: (50000, 32, 32, 3), uint8
    start = (severity - 1) * IMAGES_PER_SEVERITY
    img = data[start + index]  # (32, 32, 3)
    return img


def main():
    parser = argparse.ArgumentParser(description="Generate Integrated Gradients explanations")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--data_dir", type=str, default="./data/cifar10", help="CIFAR-10 data directory")
    parser.add_argument("--cifar10c_dir", type=str, default="./data/cifar10c/CIFAR-10-C",
                        help="Path to extracted CIFAR-10-C directory (containing .npy files)")
    parser.add_argument("--output_dir", type=str, default="./attributions", help="Directory to save attribution maps")
    parser.add_argument("--n_steps", type=int, default=50, help="Number of steps for Integrated Gradients")
    parser.add_argument("--num_images", type=int, default=150,
                        help="Number of test images to explain (default: 150 for quick runs)")
    parser.add_argument("--corruptions", type=str, nargs="+",
                        default=["gaussian_noise", "brightness"],
                        help="CIFAR-10-C corruption types")
    parser.add_argument("--severity", type=int, default=3, choices=[1, 2, 3, 4, 5],
                        help="Corruption severity level (1-5)")
    parser.add_argument("--save_heatmaps", action="store_true", help="Also save heatmap images (slower)")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    attributor = get_integrated_gradients(model, baseline=None)

    # Load CIFAR-10 test (clean)
    transform = get_transform()
    test_dataset = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)
    num_images = args.num_images or len(test_dataset)
    num_images = min(num_images, len(test_dataset))

    os.makedirs(args.output_dir, exist_ok=True)
    clean_dir = os.path.join(args.output_dir, "clean")
    os.makedirs(clean_dir, exist_ok=True)

    # Baseline for IG: same shape as input, zero tensor (common choice for normalized images)
    baseline = torch.zeros(1, 3, 32, 32, device=device)

    for idx in range(num_images):
        img, _ = test_dataset[idx]
        img_batch = img.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(img_batch).argmax(dim=1).item()
        attr = compute_attribution(attributor, img_batch, pred, baseline=baseline, n_steps=args.n_steps)
        attr_np = attr.squeeze(0).detach().cpu().numpy()
        np.save(os.path.join(clean_dir, f"{idx:05d}.npy"), attr_np)
        if args.save_heatmaps:
            save_attribution_heatmap(attr, os.path.join(clean_dir, f"{idx:05d}.png"))
        if (idx + 1) % 500 == 0:
            print(f"Clean: {idx + 1}/{num_images}")

    # Corrupted: CIFAR-10-C
    for corruption in args.corruptions:
        corrupt_dir = os.path.join(args.output_dir, "corrupted", corruption, str(args.severity))
        os.makedirs(corrupt_dir, exist_ok=True)
        for idx in range(num_images):
            raw = load_cifar10c_image(args.cifar10c_dir, corruption, args.severity, idx)
            # raw: (32, 32, 3) uint8; convert to tensor and normalize
            img = torch.from_numpy(raw).permute(2, 0, 1).float() / 255.0
            img = (img - torch.tensor(CIFAR10_MEAN).view(3, 1, 1)) / torch.tensor(CIFAR10_STD).view(3, 1, 1)
            img_batch = img.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(img_batch).argmax(dim=1).item()
            attr = compute_attribution(attributor, img_batch, pred, baseline=baseline, n_steps=args.n_steps)
            attr_np = attr.squeeze(0).detach().cpu().numpy()
            np.save(os.path.join(corrupt_dir, f"{idx:05d}.npy"), attr_np)
            if args.save_heatmaps:
                save_attribution_heatmap(attr, os.path.join(corrupt_dir, f"{idx:05d}.png"))
            if (idx + 1) % 500 == 0:
                print(f"Corrupted {corruption}: {idx + 1}/{num_images}")

    print(f"Attributions saved to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
