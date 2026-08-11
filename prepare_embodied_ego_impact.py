"""Prepare an IMPACT egocentric frame benchmark for embodied_ego experiments.

The script reads IMPACT v1.1 ego annotations and videos, samples one or more
frames from action segments, and writes data/embodied-ego/manifest.csv plus JPEG
frames. It avoids full video extraction by extracting one video at a time from
the downloaded zip.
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
                    label="action_" + label,
                    start_frame=start,
                    end_frame=end,
                    frame_index=(start + end) // 2,
                    segment_index=segment_index,
                )
            )
    return samples


def choose_labels(
    samples: list[SegmentSample],
    class_count: int,
    min_samples_per_class: int,
) -> list[str]:
    counts = Counter(sample.label for sample in samples)
    eligible = [
        (label, count)
        for label, count in counts.items()
        if count >= min_samples_per_class
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    if len(eligible) < class_count:
        raise ValueError(
            f"Need {class_count} labels with at least {min_samples_per_class} samples, "
            f"but only found {len(eligible)}."
        )
    return [label for label, _ in eligible[:class_count]]


def split_samples(
    samples: list[SegmentSample],
    labels: list[str],
    train_per_class: int,
    test_per_class: int,
    seed: int,
) -> list[tuple[SegmentSample, str]]:
    rng = random.Random(seed)
    by_label: dict[str, list[SegmentSample]] = defaultdict(list)
    label_set = set(labels)
    for sample in samples:
        if sample.label in label_set:
            by_label[sample.label].append(sample)

    selected: list[tuple[SegmentSample, str]] = []
    for label in labels:
        items = by_label[label]
        participants = sorted({item.participant for item in items})
        rng.shuffle(participants)

        best_split: tuple[list[SegmentSample], list[SegmentSample]] | None = None
        for split_point in range(1, len(participants)):
            test_participants = set(participants[:split_point])
            train = [item for item in items if item.participant not in test_participants]
            test = [item for item in items if item.participant in test_participants]
            if len(train) >= train_per_class and len(test) >= test_per_class:
                best_split = (train, test)
                break
        if best_split is None:
            shuffled = items[:]
            rng.shuffle(shuffled)
            train = shuffled[:train_per_class]
            test = shuffled[train_per_class : train_per_class + test_per_class]
        else:
            train, test = best_split
            rng.shuffle(train)
            rng.shuffle(test)
            train = train[:train_per_class]
            test = test[:test_per_class]
        if len(train) < train_per_class or len(test) < test_per_class:
            raise ValueError(f"Label {label} does not have enough train/test samples.")
        selected.extend((item, "train") for item in train)
        selected.extend((item, "test") for item in test)
    return selected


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


def frame_indices_for_segment(sample: SegmentSample, frames_per_segment: int) -> list[int]:
    if frames_per_segment <= 1 or sample.end_frame <= sample.start_frame:
        return [sample.frame_index]
    span = sample.end_frame - sample.start_frame
    return [
        sample.start_frame + round(span * (index + 1) / (frames_per_segment + 1))
        for index in range(frames_per_segment)
    ]


def materialize_frames(
    selected: list[tuple[SegmentSample, str]],
    video_zip: Path,
    output_root: Path,
    frames_per_segment: int,
) -> list[dict[str, str]]:
    frames_root = output_root / "frames"
    if frames_root.exists():
        shutil.rmtree(frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    by_video: dict[str, list[tuple[SegmentSample, str]]] = defaultdict(list)
    for sample, split in selected:
        by_video[sample.video_zip_path].append((sample, split))

    rows: list[dict[str, str]] = []
    with ZipFile(video_zip) as zf, tempfile.TemporaryDirectory(dir=output_root) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for index, (zip_member, video_samples) in enumerate(sorted(by_video.items()), start=1):
            print(f"[{index}/{len(by_video)}] extracting {zip_member} ({len(video_samples)} frames)", flush=True)
            extracted = Path(zf.extract(zip_member, path=tmp_dir))
            try:
                for sample, split in video_samples:
                    safe_label = sample.label.replace("/", "_")
                    for frame_index in frame_indices_for_segment(sample, frames_per_segment):
                        frame_name = (
                            f"{sample.video_id}_seg{sample.segment_index:04d}_"
                            f"f{frame_index:06d}.jpg"
                        )
                        rel_path = Path("frames") / split / safe_label / frame_name
                        out_path = output_root / rel_path
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        frame = read_frame(extracted, frame_index)
                        if not cv2.imwrite(str(out_path), frame):
                            raise RuntimeError(f"Could not write {out_path}")
                        rows.append(
                            {
                                "path": rel_path.as_posix(),
                                "label": safe_label,
                                "split": split,
                                "video_id": sample.video_id,
                                "frame_index": str(frame_index),
                            }
                        )
            finally:
                try:
                    extracted.unlink()
                except FileNotFoundError:
                    pass
    rows.sort(key=lambda row: (row["split"], row["label"], row["path"]))
    return rows


def write_manifest(rows: list[dict[str, str]], output_root: Path) -> None:
    manifest = output_root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "split", "video_id", "frame_index"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {manifest} ({len(rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impact-root", default="data/impact/v1.1")
    parser.add_argument("--output-root", default="data/embodied-ego")
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--classes-per-task", type=int, default=5)
    parser.add_argument("--train-per-class", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--frames-per-segment", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    impact_root = Path(args.impact_root)
    annotation_root = impact_root / "annotations_extracted" / "IMPACT-v1.1"
    video_zip = impact_root / "videos" / "IMPACT-v1.1-videos-ego.zip"
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    class_count = args.num_tasks * args.classes_per_task
    min_samples = args.train_per_class + args.test_per_class
    samples = collect_samples(annotation_root, video_zip)
    labels = choose_labels(samples, class_count, min_samples)
    selected = split_samples(
        samples,
        labels,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    print(f"selected {len(labels)} labels and {len(selected)} frame samples", flush=True)
    rows = materialize_frames(selected, video_zip, output_root, args.frames_per_segment)
    write_manifest(rows, output_root)


if __name__ == "__main__":
    main()
