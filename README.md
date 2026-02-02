# Stability of Interpretability Methods under Distribution Shift

A reproducible research codebase for evaluating how **Integrated Gradients** explanations behave when a vision model (ResNet-18) is evaluated under **distribution shift** (CIFAR-10 vs CIFAR-10-C).

## Motivation

Interpretability methods such as Integrated Gradients produce attribution maps that highlight input regions important for the model’s prediction. When the input distribution shifts (e.g., due to corruptions like noise or blur), predictions and explanations may change. This experiment measures **explanation stability**: how similar are attributions on clean images vs. their corrupted counterparts? Lower similarity indicates that explanations are sensitive to distribution shift, which may affect their reliability in real-world or degraded data settings.

## Setup

- **Framework:** PyTorch  
- **Dataset:** CIFAR-10 (training) and CIFAR-10-C (evaluation under corruption)  
- **Model:** ResNet-18  
- **Interpretability method:** Integrated Gradients (via Captum)
  
We use a zero baseline for Integrated Gradients, which is standard but may affect attribution stability; exploring alternative baselines is left for future work.

### Environment

```bash
pip install -r requirements.txt
```

### Data

1. **CIFAR-10** (for training and clean test):  
   ```bash
   python data/download_cifar10.py --data_dir ./data/cifar10
   ```
   Uses torchvision’s built-in CIFAR-10; data is downloaded to `--data_dir`.

2. **CIFAR-10-C** (for corrupted test):  
   ```bash
   python data/download_cifar10c.py --data_dir ./data/cifar10c
   ```
   Downloads CIFAR-10-C from Zenodo (Hendrycks & Dietterich, ICLR 2019) and extracts it. If the automatic download fails, download manually from [Zenodo record 2535967](https://zenodo.org/record/2535967) and place `CIFAR-10-C.tar` in `./data/cifar10c/`, then run the script again.  
   Expected layout after extraction: `./data/cifar10c/CIFAR-10-C/` containing `.npy` files (e.g. `gaussian_noise.npy`, `defocus_blur.npy`, `brightness.npy`) with shape `(50000, 32, 32, 3)` (5 severities × 10k images).

## How to Run

### 1. Train ResNet-18 on CIFAR-10

```bash
python train.py --data_dir ./data/cifar10 --save_dir ./checkpoints --epochs 100 --batch_size 128
```

- Trains ResNet-18 on clean CIFAR-10 with standard preprocessing (normalization, RandomCrop, RandomHorizontalFlip).
- Saves checkpoint to `./checkpoints/resnet18_cifar10.pt`.

### 2. Generate Integrated Gradients Explanations

```bash
python explain.py --checkpoint ./checkpoints/resnet18_cifar10.pt --data_dir ./data/cifar10 --cifar10c_dir ./data/cifar10c/CIFAR-10-C --output_dir ./attributions --n_steps 50 --corruptions gaussian_noise brightness --severity 3 --num_images 150
```

- Loads the trained model and computes Integrated Gradients attributions for the **predicted class** on:
  - **Clean** CIFAR-10 test images.
  - **Corrupted** CIFAR-10-C images for the given corruptions and severity.
- Saves attribution maps as `.npy` files under `./attributions/clean/` and `./attributions/corrupted/<corruption>/<severity>/`.
- Optional: `--num_images N` limits to the first N test images; `--save_heatmaps` also writes heatmap images.

### 3. Evaluate Explanation Stability

```bash
python evaluate.py --attribution_dir ./attributions --output_csv ./results/stability_results.csv --severity 3 --checkpoint ./checkpoints/resnet18_cifar10.pt --data_dir ./data/cifar10 --cifar10c_dir ./data/cifar10c/CIFAR-10-C
```

- For each image index, loads clean and corrupted attribution maps.
- Computes **cosine similarity** and **pixel-wise (Pearson) correlation** between clean and corrupted attributions.
- Aggregates **mean (and std)** per corruption type and logs corruption accuracy.
- Writes a CSV to `./results/stability_results.csv` with columns: `corruption`, `severity`, `num_images`, `cosine_similarity_mean`, `cosine_similarity_std`, `pixel_correlation_mean`, `pixel_correlation_std`, `clean_accuracy`, `corruption_accuracy`, `accuracy_drop`.

## Expected Outputs

- **Training:** Checkpoint file `resnet18_cifar10.pt` in `--save_dir`. Training accuracy on CIFAR-10 typically reaches ~93–95% after 100 epochs with the default settings.
- **Explanations:** `.npy` attribution arrays under `attributions/clean/` and `attributions/corrupted/<corruption>/<severity>/` (shape per image: `(3, 32, 32)`).
- **Stability:** CSV table of average cosine similarity and pixel correlation per corruption. Higher values indicate more stable explanations under that corruption; lower values indicate greater sensitivity to distribution shift.

## Repository Structure

```
project_root/
├── data/
│   ├── download_cifar10.py
│   └── download_cifar10c.py
├── models/
│   └── resnet.py
├── train.py
├── explain.py
├── evaluate.py
├── utils/
│   ├── attribution.py   # Integrated Gradients (Captum)
│   ├── metrics.py       # Cosine similarity, pixel correlation
│   └── visualization.py
├── requirements.txt
└── README.md
```

All scripts use **argparse**; paths are specified via arguments (no hard-coded paths). Run each script with `--help` for full options.
