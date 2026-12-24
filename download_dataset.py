#!/usr/bin/env python3
"""
E9 241: Digital Image Processing — Dataset Downloader & Folder Organizer
========================================================================
Downloads, normalizes to 512x512 RGB PNGs, and organizes the benchmark folders
for the E9 241 project without running any experiments (no VAE reconstruction,
degradations, spectral transforms, or plotting).

Output Folder Structure
-----------------------
<root>/
├── raw_512/
│   ├── real_ffhq/          # 100 real FFHQ images (Ryan-sjtu/ffhq512-caption)
│   ├── stylegan2/          # 100 StyleGAN2 faces (Subh775/Deepface_Annotated_3K)
│   ├── stylegan3/          # 100 StyleGAN3 faces (balgot/stylegan3-annotated)
│   └── stable_diffusion/   # 100 Stable Diffusion images (TheKernel01/AIGC-Detection-Benchmark)
├── verification/           # 8 canonical 512x512 test images (sinusoids, 2D impulse grids, 1/f^2)
└── metadata.csv            # Index mapping every file to its class and source URL

Usage
-----
    pip install datasets pillow numpy

    # Download & organize all folders (100 images per class):
    python download_dataset.py --root ./dip_dataset --num-images 100
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("E9241_Download")

TARGET_SIZE = 512


def normalize_to_512_rgb(img: Image.Image, target_size: int = TARGET_SIZE) -> Image.Image:
    """Center-crop to square and bicubic-resize to 512x512 RGB."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w == target_size and h == target_size:
        return rgb
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    cropped = rgb.crop((left, top, left + side, top + side))
    if side == target_size:
        return cropped
    return cropped.resize((target_size, target_size), resample=Image.Resampling.BICUBIC)


def stream_hf_class(
    repo_id: str,
    split: str,
    num_images: int,
    out_dir: Path,
    class_label: str,
    source_url: str,
    filter_fn: Optional[Callable[[dict], bool]] = None,
    data_files: Optional[Union[str, List[str]]] = None,
) -> List[Dict[str, Union[str, int, float]]]:
    """Stream `num_images` samples from Hugging Face and save as 512x512 PNGs."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("img_*.png"))
    if len(existing) >= num_images:
        logger.info("Found %d existing images in %s; skipping.", len(existing), out_dir)
        return [
            {
                "image_id": p.stem,
                "class_label": class_label,
                "filepath": str(p),
                "source_url": source_url,
            }
            for p in existing[:num_images]
        ]

    logger.info("Streaming %d '%s' images from %s...", num_images, class_label, repo_id)
    load_kwargs = {"split": split, "streaming": True}
    if data_files is not None:
        load_kwargs["data_files"] = data_files
    ds = load_dataset(repo_id, **load_kwargs)
    records: List[Dict[str, Union[str, int, float]]] = []
    count = 0

    for row in ds:
        if filter_fn is not None and not filter_fn(row):
            continue
        img_obj = row.get("image")
        if img_obj is None:
            continue
        if not isinstance(img_obj, Image.Image):
            try:
                img_obj = Image.open(io.BytesIO(img_obj["bytes"]))
            except Exception:
                continue

        out_path = out_dir / f"img_{count:03d}.png"
        normalize_to_512_rgb(img_obj).save(out_path, format="PNG", compress_level=1)
        records.append(
            {
                "image_id": out_path.stem,
                "class_label": class_label,
                "filepath": str(out_path),
                "source_url": source_url,
            }
        )
        count += 1
        if count >= num_images:
            break

    if count < num_images:
        raise RuntimeError(f"Only retrieved {count}/{num_images} images from {repo_id}")
    logger.info("Saved %d images to %s", count, out_dir)
    return records


def build_verification_folder(ver_dir: Path, size: int = TARGET_SIZE, seed: int = 27693) -> List[Dict[str, Union[str, int, float]]]:
    """Generate canonical 512x512 sinusoids, 2D impulse grids, and 1/f^2 test images."""
    ver_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64), indexing="ij")
    records: List[Dict[str, Union[str, int, float]]] = []

    def _save(arr01: np.ndarray, name: str) -> None:
        u8 = np.clip(np.rint(arr01 * 255.0), 0, 255).astype(np.uint8)
        out_p = ver_dir / name
        Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB").save(out_p, format="PNG", compress_level=1)
        records.append(
            {
                "image_id": out_p.stem,
                "class_label": "verification",
                "filepath": str(out_p),
                "source_url": "synthetic_canonical",
            }
        )

    _save(0.5 + 0.45 * np.cos(2.0 * np.pi * 16.0 * x / size), "sinusoid_horiz_f16.png")
    _save(0.5 + 0.45 * np.cos(2.0 * np.pi * 32.0 * y / size), "sinusoid_vert_f32.png")
    _save(0.5 + 0.45 * np.cos(2.0 * np.pi * (24.0 * x + 24.0 * y) / size), "sinusoid_diag_f24_24.png")

    for period in (2, 4, 8):
        grid = np.zeros((size, size), dtype=np.float64)
        grid[::period, ::period] = 1.0
        _save(grid, f"impulse_grid_p{period}.png")

    fy = np.fft.fftshift(np.fft.fftfreq(size) * size)
    fx = np.fft.fftshift(np.fft.fftfreq(size) * size)
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    R = np.sqrt(FX**2 + FY**2)

    ring = np.exp(-0.5 * ((R - 48.0) / 1.0) ** 2) * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(size, size)))
    ring_s = np.real(np.fft.ifft2(np.fft.ifftshift(ring)))
    _save((ring_s - ring_s.min()) / (ring_s.max() - ring_s.min() + 1e-12), "sinusoid_ring_r48.png")

    amp = 1.0 / np.maximum(R, 1.0) ** 1.0  # PSD ~ 1 / f^2.0
    amp[R == 0] = 0.0
    pl = np.real(np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * rng.uniform(0, 2 * np.pi, size=(size, size))))))
    _save((pl - pl.min()) / (pl.max() - pl.min() + 1e-12), "natural_powerlaw_alpha2.png")

    logger.info("Saved %d canonical test images to %s", len(records), ver_dir)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and organize the E9 241 dataset folders.")
    parser.add_argument("--root", type=str, default="./dip_dataset", help="Output dataset root directory")
    parser.add_argument("--num-images", type=int, default=100, help="Images per class (default: 100)")
    args = parser.parse_args()

    root = Path(args.root)
    raw_dir = root / "raw_512"
    all_records: List[Dict[str, Union[str, int, float]]] = []

    all_records.extend(
        stream_hf_class(
            repo_id="Ryan-sjtu/ffhq512-caption",
            split="train",
            num_images=args.num_images,
            out_dir=raw_dir / "real_ffhq",
            class_label="real_ffhq",
            source_url="https://huggingface.co/datasets/Ryan-sjtu/ffhq512-caption",
        )
    )
    all_records.extend(
        stream_hf_class(
            repo_id="Subh775/Deepface_Annotated_3K",
            split="train",
            num_images=args.num_images,
            out_dir=raw_dir / "stylegan2",
            class_label="stylegan2",
            source_url="https://huggingface.co/datasets/Subh775/Deepface_Annotated_3K",
        )
    )
    all_records.extend(
        stream_hf_class(
            repo_id="balgot/stylegan3-annotated",
            split="train",
            num_images=args.num_images,
            out_dir=raw_dir / "stylegan3",
            class_label="stylegan3",
            source_url="https://huggingface.co/datasets/balgot/stylegan3-annotated",
            data_files=["*.zip"],
        )
    )
    all_records.extend(
        stream_hf_class(
            repo_id="TheKernel01/AIGC-Detection-Benchmark",
            split="test",
            num_images=args.num_images,
            out_dir=raw_dir / "stable_diffusion",
            class_label="stable_diffusion",
            source_url="https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark",
            filter_fn=lambda row: int(row.get("generator", -1)) in (9, 10, 11),
        )
    )

    all_records.extend(build_verification_folder(root / "verification"))

    csv_path = root / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "class_label", "filepath", "source_url"])
        writer.writeheader()
        writer.writerows(all_records)
    logger.info("Done. Wrote %d rows to %s", len(all_records), csv_path)


if __name__ == "__main__":
    main()