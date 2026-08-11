"""Plot component-signature t-SNE coordinates for functional atoms.

This script uses the precomputed coordinates in
outputs/figures/functional_atoms_tsne.csv. It does not recompute t-SNE or scan
checkpoint directories.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def read_coordinates(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords: List[tuple[float, float]] = []
    task_ids: List[int] = []
    atom_types: List[str] = []

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"x", "y", "task_id", "atom_type"}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required CSV columns: {missing}")

        for row in reader:
            coords.append((float(row["x"]), float(row["y"])))
            task_ids.append(int(row["task_id"]))
            atom_types.append(row["atom_type"].strip().lower())

    if not coords:
        raise RuntimeError(f"No coordinates found in {csv_path}")

    return np.array(coords), np.array(task_ids), np.array(atom_types)


def read_metadata(metadata_path: Path) -> Dict[str, object]:
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    deltas = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(deltas * deltas, axis=2))


def mean_nearest_neighbor_distance(coords: np.ndarray) -> float | None:
    if len(coords) < 2:
        return None
    distances = pairwise_distances(coords)
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances, axis=1).mean())


def mean_centroid_distance(coords: np.ndarray) -> float | None:
    if len(coords) == 0:
        return None
    centroid = coords.mean(axis=0, keepdims=True)
    distances = np.sqrt(np.sum((coords - centroid) ** 2, axis=1))
    return float(distances.mean())


def compute_dispersion_metrics(
    coords: np.ndarray, atom_types: np.ndarray
) -> Dict[str, float | None]:
    shared_coords = coords[atom_types == "shared"]
    private_coords = coords[atom_types == "private"]
    shared_nn = mean_nearest_neighbor_distance(shared_coords)
    private_nn = mean_nearest_neighbor_distance(private_coords)
    shared_centroid = mean_centroid_distance(shared_coords)
    private_centroid = mean_centroid_distance(private_coords)
    return {
        "shared_mean_nearest_neighbor_distance": shared_nn,
        "private_mean_nearest_neighbor_distance": private_nn,
        "shared_mean_centroid_distance": shared_centroid,
        "private_mean_centroid_distance": private_centroid,
        "private_to_shared_nn_ratio": None
        if shared_nn in (None, 0.0) or private_nn is None
        else float(private_nn / shared_nn),
        "private_to_shared_centroid_ratio": None
        if shared_centroid in (None, 0.0) or private_centroid is None
        else float(private_centroid / shared_centroid),
    }


def describe_observation(metrics: Dict[str, float | None]) -> str:
    shared_centroid = metrics["shared_mean_centroid_distance"]
    private_centroid = metrics["private_mean_centroid_distance"]

    if shared_centroid is None or private_centroid is None:
        return "Observation: not enough shared/private atoms to compare dispersion."

    if shared_centroid < private_centroid:
        return (
            "Observation: shared atoms are more clustered, while private atoms "
            "are more dispersed in the plotted t-SNE space."
        )
    if shared_centroid > private_centroid:
        return (
            "Observation: private atoms are more clustered than shared atoms "
            "in the plotted t-SNE space."
        )
    return "Observation: shared and private atoms have similar centroid dispersion."


def plot_atoms(
    coords: np.ndarray,
    task_ids: np.ndarray,
    atom_types: np.ndarray,
    output_path: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6), dpi=dpi)
    task_min = int(task_ids.min())
    task_max = int(task_ids.max())
    color_norm = plt.Normalize(vmin=task_min, vmax=task_max)
    cmap = plt.colormaps.get_cmap("turbo")
    colors = cmap(color_norm(task_ids))

    private_mask = atom_types == "private"
    shared_mask = atom_types == "shared"

    ax.scatter(
        coords[private_mask, 0],
        coords[private_mask, 1],
        c=colors[private_mask],
        marker="o",
        s=12,
        alpha=0.35,
        linewidths=0,
        label="Private atom",
    )
    ax.scatter(
        coords[shared_mask, 0],
        coords[shared_mask, 1],
        c=colors[shared_mask],
        marker="^",
        s=34,
        alpha=0.9,
        linewidths=0.3,
        edgecolors="black",
        label="Shared atom",
    )

    ax.set_title("Component signature t-SNE of functional atoms")
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)

    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=color_norm),
        ax=ax,
        pad=0.01,
    )
    colorbar.set_label("Task id", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot precomputed component-signature t-SNE coordinates."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("outputs/figures/functional_atoms_tsne.csv"),
        help="CSV with precomputed t-SNE x/y coordinates.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/figures/functional_atoms_tsne.json"),
        help="Optional metadata JSON generated with the coordinates.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/figures/functional_atoms_tsne.png"),
        help="Output figure path.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coords, task_ids, atom_types = read_coordinates(args.input_csv)
    metadata = read_metadata(args.metadata)
    metrics = compute_dispersion_metrics(coords, atom_types)

    plot_atoms(coords, task_ids, atom_types, args.output, args.dpi)

    print(f"Loaded coordinates: {args.input_csv}")
    if metadata.get("state_file"):
        print(f"Coordinate metadata state: {metadata['state_file']}")
    print(
        f"Atoms: {len(coords)} "
        f"shared={(atom_types == 'shared').sum()} "
        f"private={(atom_types == 'private').sum()}"
    )
    print(
        "Dispersion: "
        f"shared_centroid={metrics['shared_mean_centroid_distance']} "
        f"private_centroid={metrics['private_mean_centroid_distance']} "
        f"private/shared={metrics['private_to_shared_centroid_ratio']}"
    )
    print(describe_observation(metrics))
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
