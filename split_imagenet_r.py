"""Split ImageNet-R class folders into train/test folders.

Expected source layout:
    data/imagenet-r/<class_name>/*.jpg

Output layout:
    data/imagenet-r-split/train/<class_name>/*.jpg
    data/imagenet-r-split/test/<class_name>/*.jpg
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(class_dir: Path) -> list[Path]:
    return [
        path
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        if dst.exists():
            return
        dst.symlink_to(src.resolve())
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def split_class(
    class_dir: Path,
    output_root: Path,
    train_ratio: float,
    rng: random.Random,
    mode: str,
) -> tuple[int, int]:
    files = image_files(class_dir)
    rng.shuffle(files)
    if len(files) < 2:
        raise ValueError(f"Class {class_dir.name} has fewer than 2 images.")
    train_count = int(round(len(files) * train_ratio))
    train_count = max(1, min(train_count, len(files) - 1))
    train_files = files[:train_count]
    test_files = files[train_count:]

    for src in train_files:
        copy_or_link(src, output_root / "train" / class_dir.name / src.name, mode)
    for src in test_files:
        copy_or_link(src, output_root / "test" / class_dir.name / src.name, mode)
    return len(train_files), len(test_files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split ImageNet-R by class")
    parser.add_argument("--source", default="data/imagenet-r")
    parser.add_argument("--output", default="data/imagenet-r-split")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output}. Use --overwrite to recreate it."
            )
        shutil.rmtree(output)
    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be between 0 and 1.")

    class_dirs = sorted(path for path in source.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class folders found under {source}")

    rng = random.Random(args.seed)
    total_train = 0
    total_test = 0
    for class_dir in class_dirs:
        train_count, test_count = split_class(
            class_dir=class_dir,
            output_root=output,
            train_ratio=args.train_ratio,
            rng=rng,
            mode=args.mode,
        )
        total_train += train_count
        total_test += test_count

    print(f"Classes: {len(class_dirs)}")
    print(f"Train images: {total_train}")
    print(f"Test images: {total_test}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()

