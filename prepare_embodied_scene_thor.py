"""使用 AI2-THOR 生成跨室内场景语意表面分类数据集 (Embodied-Scene 20T).

该脚本在 20 个 AI2-THOR 室内场景（厨房x5、客厅x5、卧室x5、浴室x5）中随机采样视角，
提取 RGB 帧和中心像素语义标签，构造为 task-incremental 序列。
输出格式与 Embodied-Ego 一致（manifest.csv + frames/），可直接被 experiment.py 使用。

语义类别（8-way）：
    wall, floor, ceiling, furniture, appliance, window, door, other

用法：
    python prepare_embodied_scene_thor.py
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ai2thor.controller import Controller

# ---- AI2-THOR 20 个室内场景选择 ---------------------------------------------------
SCENE_POOL = {
    "kitchen":  [
        "FloorPlan1", "FloorPlan3", "FloorPlan5", "FloorPlan7", "FloorPlan9",
    ],
    "living_room": [
        "FloorPlan201", "FloorPlan203", "FloorPlan205", "FloorPlan207", "FloorPlan209",
    ],
    "bedroom": [
        "FloorPlan301", "FloorPlan303", "FloorPlan305", "FloorPlan307", "FloorPlan309",
    ],
    "bathroom": [
        "FloorPlan401", "FloorPlan403", "FloorPlan405", "FloorPlan407", "FloorPlan409",
    ],
}

# 按 task-incremental 顺序排列：kitchen(5) → living_room(5) → bedroom(5) → bathroom(5)
SCENES: List[Tuple[str, str]] = []
for room_type in ["kitchen", "living_room", "bedroom", "bathroom"]:
    for scene_name in SCENE_POOL[room_type]:
        SCENES.append((scene_name, room_type))

# ---- 语义对象类型 → 8-way 类别映射 ------------------------------------------------
SEMANTIC_8WAY: Dict[str, str] = {
    # wall
    "Wall": "wall",
    # floor
    "Floor": "floor",
    # ceiling
    "Ceiling": "ceiling",
    # furniture
    "Sofa": "furniture", "Chair": "furniture", "ArmChair": "furniture",
    "Table": "furniture", "CoffeeTable": "furniture", "SideTable": "furniture",
    "DiningTable": "furniture", "Desk": "furniture", "Ottoman": "furniture",
    "Bed": "furniture", "Cabinet": "furniture", "ShelvingUnit": "furniture",
    "Dresser": "furniture", "Nightstand": "furniture",
    "Bench": "furniture", "Cart": "furniture",
    # appliance
    "Fridge": "appliance", "Microwave": "appliance", "Toaster": "appliance",
    "CoffeeMachine": "appliance", "StoveBurner": "appliance", "StoveKnob": "appliance",
    "Television": "appliance", "Computer": "appliance",
    "Laptop": "appliance", "Kettle": "appliance", "LightSwitch": "appliance",
    "GarbageCan": "appliance",
    # window
    "Window": "window", "WindowBlind": "window",
    # door
    "Door": "door", "Doorframe": "door",
}

DEFAULT_LABEL = "other"


@dataclass
class FrameRecord:
    rgb: np.ndarray
    label: str
    scene: str
    viewpoint_id: int


def resolve_label(object_type: str) -> str:
    return SEMANTIC_8WAY.get(object_type, DEFAULT_LABEL)


def collect_frames_for_scene(
    scene_name: str,
    num_viewpoints: int = 60,
    seed: int = 42,
    target_size: Tuple[int, int] = (224, 224),
    rotation_step: int = 30,
) -> List[FrameRecord]:
    """在单个 AI2-THOR 场景中随机采样 RGB 帧和中心语义标签。"""
    rng = random.Random(seed)
    controller = Controller(
        scene=scene_name,
        width=target_size[1],
        height=target_size[0],
        fieldOfView=60,
        visibilityDistance=1.5,
        renderInstanceSegmentation=True,
        renderDepthImage=False,
    )

    try:
        event = controller.step(action="GetReachablePositions")
        reachable = list(event.metadata["actionReturn"])
        if len(reachable) == 0:
            print(f"  [{scene_name}] no reachable positions, skipping")
            return []

        sample_count = min(num_viewpoints, len(reachable))
        positions = rng.sample(reachable, sample_count) if sample_count < len(reachable) else reachable

        records: List[FrameRecord] = []
        for vp_id, pos in enumerate(positions):
            rot = rng.randint(0, 11) * rotation_step  # 0,30,60,...,330
            height = 0.9009999632835388  # default camera height
            controller.step(
                action="Teleport",
                position=pos,
                rotation=dict(x=0, y=rot, z=0),
                horizon=0,
                standing=True,
            )
            event = controller.step(action="Pass")
            rgb = event.cv2img.copy()  # BGR
            if rgb is None or rgb.size == 0:
                continue

            # ---- 获取中心像素的语义标签 ----
            instance_frame = event.instance_segmentation_frame
            if instance_frame is None:
                label = DEFAULT_LABEL
            else:
                h, w = instance_frame.shape[:2]
                cy, cx = h // 2, w // 2
                pixel_bgr = tuple(int(c) for c in instance_frame[cy, cx])  # (B,G,R)
                obj_id = event.color_to_object_id.get(pixel_bgr, None)

                if obj_id is not None:
                    object_metadata = event.get_object(obj_id)
                    if object_metadata is not None:
                        label = resolve_label(object_metadata["objectType"])
                    else:
                        label = DEFAULT_LABEL
                else:
                    label = DEFAULT_LABEL

            records.append(FrameRecord(rgb=rgb, label=label, scene=scene_name, viewpoint_id=vp_id))

        print(f"  [{scene_name}] collected {len(records)} frames, "
              f"classes: {dict(Counter(r.label for r in records))}")
        return records
    finally:
        controller.stop()


def write_dataset(
    all_records: List[List[FrameRecord]],
    output_root: Path,
    train_per_class: int = 20,
    test_per_class: int = 20,
    seed: int = 42,
) -> List[dict]:
    """将多场景帧写入磁盘并生成 manifest 行。"""
    rng = random.Random(seed)
    manifest_rows: List[dict] = []
    frames_root = output_root / "frames"
    if frames_root.exists():
        shutil.rmtree(frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    for task_id, task_records in enumerate(all_records):
        scene_name = task_records[0].scene if task_records else f"task_{task_id}"
        by_label: Dict[str, List[FrameRecord]] = defaultdict(list)
        for rec in task_records:
            by_label[rec.label].append(rec)

        for label, recs in by_label.items():
            rng.shuffle(recs)
            train_recs = recs[:train_per_class]
            test_recs = recs[train_per_class:train_per_class + test_per_class]

            for split, split_recs in [("train", train_recs), ("test", test_recs)]:
                for idx, rec in enumerate(split_recs):
                    safe_label = label.replace("/", "_")
                    fname = f"{scene_name}_vp{rec.viewpoint_id:04d}_s{idx:03d}.jpg"
                    rel_path = f"frames/{split}/{safe_label}/{fname}"
                    out_path = output_root / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_path), rec.rgb)
                    manifest_rows.append({
                        "path": rel_path.as_posix(),
                        "label": safe_label,
                        "split": split,
                        "scene": scene_name,
                        "task_id": str(task_id),
                    })

    rows = sorted(manifest_rows, key=lambda r: (r["split"], r["task_id"], r["label"], r["path"]))
    return rows


def write_manifest(rows: List[dict], output_root: Path) -> None:
    manifest = output_root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "scene", "task_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n✓ wrote {manifest} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="data/embodied-scene-thor")
    parser.add_argument("--num-viewpoints-per-scene", type=int, default=80,
                        help="每场景随机采样视角数，需 >= train+test 总和")
    parser.add_argument("--train-per-class", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"=== Embodied-Scene 20T (AI2-THOR) 数据采集 ===\n"
          f"场景数: {len(SCENES)} (kitchen×5 + living_room×5 + bedroom×5 + bathroom×5)")
    print(f"train/class: {args.train_per_class}, test/class: {args.test_per_class}")
    print(f"输出: {output_root.resolve()}\n")

    all_records: List[List[FrameRecord]] = []
    for scene_name, room_type in SCENES:
        task_idx = len(all_records)
        task_seed = args.seed + task_idx * 100
        print(f"[Task {task_idx}] {scene_name} ({room_type})")
        records = collect_frames_for_scene(
            scene_name=scene_name,
            num_viewpoints=args.num_viewpoints_per_scene,
            seed=task_seed,
        )
        all_records.append(records)

    total_frames = sum(len(r) for r in all_records)
    all_labels = set()
    for r in all_records:
        for rec in r:
            all_labels.add(rec.label)
    print(f"\n总帧数: {total_frames}, 语义类别: {sorted(all_labels)}")

    rows = write_dataset(
        all_records,
        output_root,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    write_manifest(rows, output_root)


if __name__ == "__main__":
    main()
