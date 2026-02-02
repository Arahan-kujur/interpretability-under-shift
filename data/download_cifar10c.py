"""
Download CIFAR-10-C (corrupted CIFAR-10 test set) from Zenodo.
CIFAR-10-C has 19 corruption types, 5 severity levels each.
Dataset: Hendrycks & Dietterich, ICLR 2019.
"""

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path

# Zenodo record for CIFAR-10-C (Hendrycks robustness benchmark)
CIFAR10C_ZENODO_RECORD = "2535967"
# Default base URL for Zenodo (files may be named CIFAR-10-C.tar or similar)
CIFAR10C_URL = f"https://zenodo.org/record/{CIFAR10C_ZENODO_RECORD}/files/CIFAR-10-C.tar"


def download_cifar10c(data_dir: str, url: str = CIFAR10C_URL) -> str:
    """
    Download CIFAR-10-C tarball and extract to data_dir.
    Returns path to the directory containing corruption .npy files.
    """
    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, "CIFAR-10-C.tar")

    if os.path.isfile(tar_path):
        print(f"Found existing {tar_path}, skipping download.")
    else:
        print(f"Downloading CIFAR-10-C from {url} ...")
        try:
            urllib.request.urlretrieve(url, tar_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download CIFAR-10-C from {url}. "
                "You may download manually from https://zenodo.org/record/2535967 "
                "and place CIFAR-10-C.tar in the data directory."
            ) from e
        print("Download complete.")

    extract_dir = os.path.join(data_dir, "CIFAR-10-C")
    if not os.path.isdir(extract_dir):
        print(f"Extracting to {extract_dir} ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(data_dir)
        print("Extraction complete.")
    else:
        print(f"Found existing {extract_dir}, skipping extraction.")

    return extract_dir


def main():
    parser = argparse.ArgumentParser(description="Download CIFAR-10-C")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/cifar10c",
        help="Directory to save CIFAR-10-C data (tarball and extracted files)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=CIFAR10C_URL,
        help="Override URL for CIFAR-10-C tarball",
    )
    args = parser.parse_args()

    out_dir = download_cifar10c(args.data_dir, args.url)
    print(f"CIFAR-10-C ready at {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
