from argparse import Namespace
from pathlib import Path

import pytest
from PIL import Image

from experiment import build_embodied_ego


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color).save(path)


def _args(root: Path, num_tasks: int = 2, classes_per_task: int = 2) -> Namespace:
    return Namespace(
        data_root=str(root),
        no_pretrained=True,
        no_download=True,
        seed=7,
        num_tasks=num_tasks,
        classes_per_task=classes_per_task,
        max_train_per_class=2,
        max_test_per_class=1,
        batch_size=2,
        num_workers=0,
        device="cpu",
    )


def _populate_imagefolder(root: Path, class_count: int = 4) -> None:
    for split in ["train", "test"]:
        for class_idx in range(class_count):
            label = f"noun_{class_idx:02d}"
            count = 3 if split == "train" else 2
            for image_idx in range(count):
                _write_image(
                    root / split / label / f"{image_idx}.jpg",
                    (class_idx * 30, image_idx * 20, 100),
                )


def test_embodied_ego_imagefolder_builds_tasks_and_remaps_labels(tmp_path):
    _populate_imagefolder(tmp_path)

    tasks = build_embodied_ego(_args(tmp_path))

    assert len(tasks) == 2
    for task in tasks:
        images, targets = next(iter(task["train_loader"]))
        assert images.shape[0] == 2
        assert set(targets.tolist()).issubset({0, 1})


def test_embodied_ego_manifest_builds_tasks(tmp_path):
    rows = ["path,label,split\n"]
    for split in ["train", "test"]:
        for class_idx in range(4):
            label = f"noun_{class_idx:02d}"
            count = 3 if split == "train" else 2
            for image_idx in range(count):
                rel_path = Path("frames") / split / label / f"{image_idx}.jpg"
                _write_image(tmp_path / rel_path, (class_idx * 30, image_idx * 20, 120))
                rows.append(f"{rel_path.as_posix()},{label},{split}\n")
    (tmp_path / "manifest.csv").write_text("".join(rows), encoding="utf-8")

    tasks = build_embodied_ego(_args(tmp_path))

    assert len(tasks) == 2
    _, targets = next(iter(tasks[0]["test_loader"]))
    assert set(targets.tolist()).issubset({0, 1})


def test_embodied_ego_raises_when_class_budget_is_too_large(tmp_path):
    _populate_imagefolder(tmp_path, class_count=3)

    with pytest.raises(ValueError, match="Embodied-Ego has only 3"):
        build_embodied_ego(_args(tmp_path, num_tasks=2, classes_per_task=2))
