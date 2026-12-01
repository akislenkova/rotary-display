"""
Dataset Download Helper
=======================
Downloads and organizes all datasets needed for EndoRobot training.

Usage:
    python scripts/download_data.py --all
    python scripts/download_data.py --datasets polypgen cholecseg8k scared
    python scripts/download_data.py --list

Datasets are downloaded to data/raw/<dataset_name>/
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# Registry of dataset sources and download instructions
DATASETS = {
    "polypgen": {
        "description": "Multi-centre polyp detection & segmentation (3,762 labels, 6 centres)",
        "url": "https://www.synapse.org/#!Synapse:syn26376615",
        "paper": "https://www.nature.com/articles/s41597-023-01981-y",
        "size": "~12 GB",
        "access": "Synapse account required, request access via portal",
        "auto_download": False,
    },
    "cvc_hdclassif": {
        "description": "Polyp classification: adenomatous vs non-adenomatous (1,126 HD images)",
        "url": "http://www.cvc.uab.es/CVC-Colon/index.php/databases/",
        "paper": "https://www.frontiersin.org/articles/10.3389/fonc.2024.1417862",
        "size": "~2 GB",
        "access": "Request access from CVC-Barcelona",
        "auto_download": False,
    },
    "polyp_size": {
        "description": "Polyp sizing with Paris/histological labels (42 videos)",
        "url": "https://github.com/LiJinghao1/Polyp-Size",
        "paper": "https://www.nature.com/articles/s41597-025-05251-x",
        "size": "~5 GB",
        "access": "Public GitHub repository",
        "auto_download": True,
    },
    "hyperkvasir": {
        "description": "GI tract imagery for pre-training (110k images)",
        "url": "https://datasets.simula.no/hyper-kvasir/",
        "paper": "https://www.nature.com/articles/s41597-020-00622-y",
        "size": "~58 GB",
        "access": "Public download",
        "auto_download": True,
    },
    "cholecseg8k": {
        "description": "Laparoscopic anatomy segmentation, 13 classes (8,080 frames)",
        "url": "https://www.kaggle.com/datasets/newslab/cholecseg8k",
        "paper": "https://arxiv.org/abs/2012.12453",
        "size": "~3 GB",
        "access": "Kaggle (free account)",
        "auto_download": False,
    },
    "spinal_nerve": {
        "description": "Spinal nerve endoscopy segmentation (~10k frames, MICCAI 2023)",
        "url": "https://github.com/med-air/FUNet",
        "paper": "https://arxiv.org/abs/2307.10955",
        "size": "~4 GB",
        "access": "Request from authors / GitHub",
        "auto_download": False,
    },
    "bess_neural": {
        "description": "Biportal endoscopic spine surgery neural tissue (6,410 images)",
        "url": "https://bmcmedimaging.biomedcentral.com/articles/10.1186/s12880-025-01918-4",
        "paper": "https://bmcmedimaging.biomedcentral.com/articles/10.1186/s12880-025-01918-4",
        "size": "~2 GB",
        "access": "Request from authors",
        "auto_download": False,
    },
    "scared": {
        "description": "Stereo endoscopy depth estimation, Da Vinci Xi (MICCAI Challenge)",
        "url": "https://endovissub2019-scared.grand-challenge.org/",
        "paper": "https://arxiv.org/abs/2101.01133",
        "size": "~20 GB",
        "access": "Grand Challenge registration required",
        "auto_download": False,
    },
    "endoslam": {
        "description": "Endoscopic SLAM with 6DOF pose ground truth (35 sub-datasets)",
        "url": "https://github.com/CapsuleEndoscope/EndoSLAM",
        "paper": "https://arxiv.org/abs/2006.16670",
        "size": "~8 GB",
        "access": "Public GitHub repository",
        "auto_download": True,
    },
    "endoscapes": {
        "description": "Laparoscopic cholecystectomy CVS + anatomy (201 videos)",
        "url": "https://github.com/CAMMA-public/Endoscapes",
        "paper": "https://www.nature.com/articles/s41597-025-04642-4",
        "size": "~15 GB",
        "access": "Public GitHub / Zenodo",
        "auto_download": True,
    },
    "hamlyn": {
        "description": "In-vivo stereo laparoscopy depth & reconstruction",
        "url": "http://hamlyn.doc.ic.ac.uk/vision/",
        "paper": "https://davidrecasens.github.io/EndoDepthAndMotion/",
        "size": "~5 GB",
        "access": "Request from Hamlyn Centre, Imperial College",
        "auto_download": False,
    },
    "sea": {
        "description": "Spine Endoscopic Atlas: instrument segmentation (48,510 images)",
        "url": "https://github.com/med-air/SEA",
        "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12491453/",
        "size": "~10 GB",
        "access": "Public GitHub repository",
        "auto_download": True,
    },
}


def list_datasets():
    """Print all available datasets with details."""
    print("\n" + "=" * 80)
    print("EndoRobot Dataset Registry")
    print("=" * 80)

    for name, info in DATASETS.items():
        auto = "AUTO" if info["auto_download"] else "MANUAL"
        print(f"\n  [{auto}] {name}")
        print(f"         {info['description']}")
        print(f"         Size: {info['size']}")
        print(f"         URL:  {info['url']}")
        if not info["auto_download"]:
            print(f"         Access: {info['access']}")

    auto_count = sum(1 for d in DATASETS.values() if d["auto_download"])
    manual_count = len(DATASETS) - auto_count
    print(f"\n  {auto_count} auto-downloadable, {manual_count} require manual access")
    print(f"  Total estimated size: ~144 GB")
    print()


def download_dataset(name: str, output_dir: Path):
    """Download a single dataset."""
    if name not in DATASETS:
        logger.error(f"Unknown dataset: {name}")
        return False

    info = DATASETS[name]
    target_dir = output_dir / name
    target_dir.mkdir(parents=True, exist_ok=True)

    if not info["auto_download"]:
        print(f"\n  [{name}] requires manual download:")
        print(f"    1. Visit: {info['url']}")
        print(f"    2. {info['access']}")
        print(f"    3. Place files in: {target_dir}")
        return False

    print(f"\n  Downloading {name} ({info['size']})...")
    print(f"    Source: {info['url']}")
    print(f"    Target: {target_dir}")

    # For auto-downloadable datasets, provide the git clone / wget commands
    url = info["url"]
    if "github.com" in url:
        import subprocess
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(target_dir)],
                check=True,
                timeout=600,
            )
            print(f"    ✓ Downloaded {name}")
            return True
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
            print(f"    ✗ Download failed: {e}")
            print(f"    Manual: git clone {url} {target_dir}")
            return False
    else:
        print(f"    Manual download required: {url}")
        print(f"    Place files in: {target_dir}")
        return False


def create_directory_structure(output_dir: Path):
    """Create the expected directory structure."""
    for name in DATASETS:
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    print(f"Created directory structure in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download EndoRobot datasets")
    parser.add_argument("--list", action="store_true", help="List all datasets")
    parser.add_argument("--all", action="store_true", help="Download all auto-downloadable datasets")
    parser.add_argument("--datasets", nargs="+", help="Specific datasets to download")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--structure-only", action="store_true", help="Just create directories")
    args = parser.parse_args()

    if args.list:
        list_datasets()
        return

    output_dir = Path(args.output)

    if args.structure_only:
        create_directory_structure(output_dir)
        return

    if args.all:
        targets = [name for name, info in DATASETS.items() if info["auto_download"]]
        manual = [name for name, info in DATASETS.items() if not info["auto_download"]]
    elif args.datasets:
        targets = args.datasets
        manual = []
    else:
        parser.print_help()
        return

    print(f"Downloading {len(targets)} datasets to {output_dir}")
    create_directory_structure(output_dir)

    success = 0
    for name in targets:
        if download_dataset(name, output_dir):
            success += 1

    print(f"\n{'=' * 40}")
    print(f"Downloaded: {success}/{len(targets)}")

    if manual:
        print(f"\nThe following datasets require manual download:")
        for name in manual:
            info = DATASETS[name]
            print(f"  - {name}: {info['url']}")
            print(f"    → Place in: {output_dir / name}")


if __name__ == "__main__":
    main()
