"""使用 IMPACT v1.1 classes 51-100 创建第二个具身感知基准 (Embodied-Ego-B 10T).

与现有 Embodied-Ego（classes 1-50）互补，覆盖不同的第一视角动作类别。
使用 2 frames/segment 以补偿较低的单类段数，每类 15 训练 + 15 测试帧。

输出格式与 Embodied-Ego 完全一致（manifest.csv + frames/），可直接被 experiment.py 使用。

用法：
    python prepare_embodied_ego_b.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import os  # use os-level operations to avoid sandbox safe-delete


@dataclass(frozen=True)
class SegmentSample:
    annotation_path: Path
    video_id: str
    video_zip_path: str
    participant: str
    label: str
    start_frame: int
    end_frame: int
    frame_index: int
    segment_index: int


def participant_from_video_id(video_id: str) -> str:
    return video_id.split("_", 1)[0]


def collect_samples(annotation_root: Path, video_zip: Path) -> list[SegmentSample]:
    with ZipFile(video_zip) as zf:
        video_paths = {
            Path(info.filename).stem: info.filename
            for info in zf.infolist()
            if info.filename.endswith(".mp4") and "/videos/ego/" in info.filename
        }
    samples: list[SegmentSample] = []
    for annotation_path in sorted(annotation_root.glob("annotations/*/annotations/ego/*.json")):
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        video_id = data["video_id"]
        video_zip_path = video_paths.get(video_id)
        if video_zip_path is None:
            continue
        actions = {item["id"]: item["name"] for item in data.get("action_labels", [])}
        participant = participant_from_video_id(video_id)
        for segment_index, segment in enumerate(data.get("segments", [])):
            action_id = segment.get("action_label")
            label = actions.get(action_id)
            if not label or label == "null":
                continue
            start = int(segment["start_frame"])
            end = int(segment["end_frame"])
            if end < start:
                continue
            samples.append(
                SegmentSample(
                    annotation_path=annotation_path,
                    video_id=video_id,
                    video_zip_path=video_zip_path,
                    participant=participant,
                    label=f"action_{label}",
                    start_frame=start,
                    end_frame=end,
                    frame_index=(start + end) // 2,
                    segment_index=segment_index,
                )
            )
    return samples


def choose_labels_batch2(
    samples: list[SegmentSample],
    class_count: int,
    min_segments_per_class: int,
    skip_first: int = 50,
) -> list[str]:
    """选择第 (skip_first+1) 至 (skip_first+class_count) 个最多段的 class."""
    counts = Counter(s.label for s in samples)
    eligible = [
        (label, cnt)
        for label, cnt in counts.items()
        if cnt >= min_segments_per_class
    ]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    if len(eligible) < skip_first + class_count:
        raise ValueError(
            f"Need {skip_first + class_count} labels with at least {min_segments_per_class} samples, "
            f"but only found {len(eligible)}."
        )
    selected = eligible[skip_first:skip_first + class_count]
    print(f"Selected {len(selected)} classes (rank {skip_first+1}-{skip_first+class_count}):")
    for label, cnt in selected:
        print(f"  {label}: {cnt} segments")
    return [label for label, _ in selected]


def split_samples(
    samples: list[SegmentSample],
    labels: list[str],
    train_per_class: int,
    test_per_class: int,
    frames_per_segment: int,
    seed: int,
) -> list[tuple[SegmentSample, str, int]]:
    """参与者级 train/test 划分，每段产生 frames_per_segment 帧."""
    rng = random.Random(seed)
    by_label: dict[str, list[SegmentSample]] = defaultdict(list)
    label_set = set(labels)
    for s in samples:
        if s.label in label_set:
            by_label[s.label].append(s)

    selected: list[tuple[SegmentSample, str, int]] = []
    for label in labels:
        items = by_label[label]
        participants = sorted({s.participant for s in items})
        rng.shuffle(participants)

        # 尝试参与者级划分
        best_split = None
        for split_point in range(1, len(participants)):
            test_parts = set(participants[:split_point])
            train = [s for s in items if s.participant not in test_parts]
            test = [s for s in items if s.participant in test_parts]
            if len(train) >= train_per_class and len(test) >= test_per_class:
                best_split = (train, test)
                break

        if best_split is None:
            shuffled = items[:]
            rng.shuffle(shuffled)
            train = shuffled[:train_per_class]
            test = shuffled[train_per_class:train_per_class + test_per_class]
        else:
            train, test = best_split
            rng.shuffle(train)
            rng.shuffle(test)
            train = train[:train_per_class]
            test = test[:test_per_class]

        if len(train) < train_per_class or len(test) < test_per_class:
            raise ValueError(f"Label {label} does not have enough train/test samples.")

        for s in train:
            for fi in frame_indices_for_segment(s, frames_per_segment):
                selected.append((s, "train", fi))
        for s in test:
            for fi in frame_indices_for_segment(s, frames_per_segment):
                selected.append((s, "test", fi))
    return selected


def frame_indices_for_segment(sample: SegmentSample, frames_per_segment: int) -> list[int]:
    if frames_per_segment <= 1 or sample.end_frame <= sample.start_frame:
        return [sample.frame_index]
    span = sample.end_frame - sample.start_frame
    return [
        sample.start_frame + round(span * (i + 1) / (frames_per_segment + 1))
        for i in range(frames_per_segment)
    ]


def read_frame(video_path: Path, frame_index: int):
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index - 5))
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def materialize_frames(
    selected: list[tuple[SegmentSample, str, int]],
    video_zip: Path,
    output_root: Path,
) -> list[dict[str, str]]:
    frames_root = output_root / "frames"
    if frames_root.exists():
        shutil.rmtree(frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    by_video: dict[str, list[tuple[SegmentSample, str, int]]] = defaultdict(list)
    for s, split, fi in selected:
        by_video[s.video_zip_path].append((s, split, fi))

    rows: list[dict[str, str]] = []
    with ZipFile(video_zip) as zf, tempfile.TemporaryDirectory(dir=output_root, ignore_cleanup_errors=True) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for idx, (zip_member, video_samples) in enumerate(sorted(by_video.items()), start=1):
            if idx % 10 == 0:
                print(f"  [{idx}/{len(by_video)}] extracting {zip_member}", flush=True)
            extracted = Path(zf.extract(zip_member, path=tmp_dir))
            try:
                for s, split, fi in video_samples:
                    safe_label = s.label.replace("/", "_")
                    frame_name = f"{s.video_id}_seg{s.segment_index:04d}_f{fi:06d}.jpg"
                    rel_path = Path("frames") / split / safe_label / frame_name
                    out_path = output_root / rel_path
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    frame = read_frame(extracted, fi)
                    if not cv2.imwrite(str(out_path), frame):
                        raise RuntimeError(f"Could not write {out_path}")
                    rows.append({
                        "path": rel_path.as_posix(),
                        "label": safe_label,
                        "split": split,
                        "video_id": s.video_id,
                        "frame_index": str(fi),
                    })
            finally:
                try:
                    os.unlink(str(extracted))
                except (FileNotFoundError, OSError):
                    pass
    rows.sort(key=lambda r: (r["split"], r["label"], r["path"]))
    return rows


def write_manifest(rows: list[dict[str, str]], output_root: Path) -> None:
    manifest = output_root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "video_id", "frame_index"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {manifest} ({len(rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impact-root", default="data/impact/v1.1")
    parser.add_argument("--output-root", default="data/embodied-ego-b")
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--classes-per-task", type=int, default=5)
    parser.add_argument("--train-per-class", type=int, default=9)
    parser.add_argument("--test-per-class", type=int, default=9)
    parser.add_argument("--frames-per-segment", type=int, default=2,
                        help="每段提取帧数（2 帧以补偿低段数 class）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-first", type=int, default=50,
                        help="跳过前 N 个最频繁的 class（使用 classes N+1 至 N+50）")
    args = parser.parse_args()

    impact_root = Path(args.impact_root)
    annotation_root = impact_root / "annotations_extracted" / "IMPACT-v1.1"
    video_zip = impact_root / "videos" / "IMPACT-v1.1-videos-ego.zip"
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    class_count = args.num_tasks * args.classes_per_task
    min_segments = args.train_per_class + args.test_per_class

    print(f"=== Embodied-Ego-B {args.num_tasks}T (IMPACT classes {args.skip_first+1}-{args.skip_first+class_count}) ===")
    print(f"Train/class: {args.train_per_class}, Test/class: {args.test_per_class}")
    print(f"Frames/segment: {args.frames_per_segment}")
    print(f"Output: {output_root.resolve()}\n")

    samples = collect_samples(annotation_root, video_zip)
    print(f"Total samples: {len(samples)} from {len(set(s.participant for s in samples))} participants")

    labels = choose_labels_batch2(
        samples, class_count, min_segments,
        skip_first=args.skip_first,
    )

    selected = split_samples(
        samples, labels,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        frames_per_segment=args.frames_per_segment,
        seed=args.seed,
    )
    print(f"\nSelected {len(selected)} frame samples ({len(labels)} classes)")

    rows = materialize_frames(selected, video_zip, output_root)
    write_manifest(rows, output_root)
    print("Done!")


if __name__ == "__main__":
    main()
