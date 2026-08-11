from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch


ROOT = Path("outputs/embodied_ego_e3_allseeds")
OUT = Path("outputs/embodied_ego_p0_analysis")
MATRIX_CSV = OUT / "embodied_ego_task_pair_shared_matrix.csv"
NUM_TASKS = 10


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_matrix() -> np.ndarray:
    return np.loadtxt(MATRIX_CSV, delimiter=",", dtype=int)


def load_seed_matrices() -> list[np.ndarray]:
    def task_sets(records: list[dict[str, object]]) -> dict[str, set[int]]:
        by_atom: dict[str, set[int]] = defaultdict(set)
        for record in records:
            by_atom[str(record["shared_component_id"])].add(int(record["task_id"]))
        return by_atom

    matrices: list[np.ndarray] = []
    for path in sorted(ROOT.glob("seed*_facade.json")):
        result = json.loads(path.read_text(encoding="utf-8"))["results"]["facade"]
        matrix = np.zeros((NUM_TASKS, NUM_TASKS), dtype=int)
        for tasks in task_sets(result.get("alignment_records", [])).values():
            valid = sorted(t for t in tasks if 0 <= t < NUM_TASKS)
            for src_i, src in enumerate(valid):
                matrix[src, src] += 1
                for dst in valid[src_i + 1 :]:
                    matrix[src, dst] += 1
                    matrix[dst, src] += 1
        matrices.append(matrix)
    return matrices


def save_heatmap(matrix: np.ndarray) -> None:
    colors = ["#f7fbff", "#d8ecf3", "#9fd4df", "#58b2c2", "#2485a6", "#0b4f74"]
    cmap = LinearSegmentedColormap.from_list("facade_blue", colors)

    masked = np.ma.masked_where(matrix == 0, matrix)
    fig, ax = plt.subplots(figsize=(3.42, 3.05), constrained_layout=True)
    ax.set_facecolor("#f4f6f8")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, int(matrix.max())), interpolation="nearest")

    ax.set_xticks(range(NUM_TASKS), [f"T{i}" for i in range(NUM_TASKS)])
    ax.set_yticks(range(NUM_TASKS), [f"T{i}" for i in range(NUM_TASKS)])
    ax.tick_params(length=0, pad=1)
    ax.set_xlabel("Current / aligned task")
    ax.set_ylabel("Previously shared task")

    ax.set_xticks(np.arange(-0.5, NUM_TASKS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, NUM_TASKS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.05)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    max_off = int(off_diag.max())
    for row in range(NUM_TASKS):
        for col in range(NUM_TASKS):
            value = int(matrix[row, col])
            if value == 0:
                continue
            is_diag = row == col
            color = "white" if value >= max(5, matrix.max() * 0.58) else "#1c2d35"
            weight = "bold" if (not is_diag and value == max_off) or value >= 8 else "normal"
            ax.text(col, row, str(value), ha="center", va="center", fontsize=6.7, color=color, weight=weight)

    ax.plot([-0.5, NUM_TASKS - 0.5], [-0.5, NUM_TASKS - 0.5], color="#263238", linewidth=0.8, alpha=0.28)
    cbar = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.025)
    cbar.outline.set_visible(False)
    cbar.set_label("Shared atom co-use count", labelpad=4)

    out_base = OUT / "embodied_ego_task_pair_shared_matrix_refined"
    fig.savefig(out_base.with_suffix(".png"), dpi=450)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_network(matrix: np.ndarray) -> None:
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    max_edge = max(1, int(off.max()))
    diag = np.diag(matrix)
    max_diag = max(1, int(diag.max()))

    fig, ax = plt.subplots(figsize=(3.42, 2.7), constrained_layout=True)
    ax.set_aspect("equal")
    ax.axis("off")

    xs = np.linspace(0.07, 0.93, NUM_TASKS)
    y = 0.36
    norm = Normalize(vmin=1, vmax=max_edge)
    cmap = LinearSegmentedColormap.from_list("edge", ["#d6e8ee", "#56a6b8", "#0a5c83"])

    for i in range(NUM_TASKS):
        for j in range(i + 1, NUM_TASKS):
            value = int(off[i, j])
            if value == 0:
                continue
            height = 0.12 + 0.045 * (j - i)
            edge = FancyArrowPatch(
                (xs[i], y),
                (xs[j], y),
                connectionstyle=f"arc3,rad={height}",
                arrowstyle="-",
                linewidth=0.55 + 1.05 * value / max_edge,
                color=cmap(norm(value)),
                alpha=0.9,
                capstyle="round",
                joinstyle="round",
            )
            ax.add_patch(edge)
            if value >= 3:
                mid_x = (xs[i] + xs[j]) / 2
                mid_y = y + height * abs(xs[j] - xs[i]) * 1.12
                ax.text(mid_x, mid_y + 0.012, str(value), ha="center", va="center", fontsize=6.2, color="#183746")

    for i, x in enumerate(xs):
        size = 46 + 86 * int(diag[i]) / max_diag
        color = "#f4a259" if i == 0 else "#2d9caa"
        if int(diag[i]) >= 9:
            color = "#0b5d7a"
        ax.scatter([x], [y], s=size, color=color, edgecolor="white", linewidth=1.0, zorder=10)
        text_color = "white" if int(diag[i]) >= 9 else "#102a33"
        ax.text(x, y, str(i), ha="center", va="center", fontsize=6.5, weight="bold", color=text_color, zorder=11)
        ax.text(x, y - 0.075, f"T{i}", ha="center", va="center", fontsize=6.7, color="#263238")

    ax.text(0.07, 0.08, "Node size: within-task shared atoms", fontsize=6.4, color="#465a63")
    ax.text(0.07, 0.035, "Arc width/color: cross-task co-use count", fontsize=6.4, color="#465a63")
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0.02, 0.9)

    out_base = OUT / "embodied_ego_task_pair_shared_network"
    fig.savefig(out_base.with_suffix(".png"), dpi=450)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_two_panel(matrix: np.ndarray) -> None:
    colors = ["#f7fbff", "#d8ecf3", "#9fd4df", "#58b2c2", "#2485a6", "#0b4f74"]
    cmap = LinearSegmentedColormap.from_list("facade_blue", colors)
    masked = np.ma.masked_where(matrix == 0, matrix)
    off = matrix.copy()
    np.fill_diagonal(off, 0)

    fig = plt.figure(figsize=(7.0, 2.65), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#f4f6f8")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=max(1, int(matrix.max())), interpolation="nearest")
    ax.set_xticks(range(NUM_TASKS), [f"T{i}" for i in range(NUM_TASKS)])
    ax.set_yticks(range(NUM_TASKS), [f"T{i}" for i in range(NUM_TASKS)])
    ax.tick_params(length=0, pad=1)
    ax.set_title("(a) Task-pair co-use matrix", loc="left", pad=4)
    ax.set_xticks(np.arange(-0.5, NUM_TASKS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, NUM_TASKS, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(NUM_TASKS):
        for col in range(NUM_TASKS):
            value = int(matrix[row, col])
            if value:
                color = "white" if value >= max(5, matrix.max() * 0.58) else "#1c2d35"
                ax.text(col, row, str(value), ha="center", va="center", fontsize=5.9, color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.02)
    cbar.outline.set_visible(False)

    axn = fig.add_subplot(gs[0, 1])
    axn.set_aspect("equal")
    axn.axis("off")
    xs = np.linspace(0.07, 0.93, NUM_TASKS)
    y = 0.32
    max_edge = max(1, int(off.max()))
    norm = Normalize(vmin=1, vmax=max_edge)
    edge_cmap = LinearSegmentedColormap.from_list("edge", ["#d6e8ee", "#56a6b8", "#0a5c83"])
    for i in range(NUM_TASKS):
        for j in range(i + 1, NUM_TASKS):
            value = int(off[i, j])
            if value == 0:
                continue
            height = 0.10 + 0.042 * (j - i)
            axn.add_patch(
                FancyArrowPatch(
                    (xs[i], y),
                    (xs[j], y),
                    connectionstyle=f"arc3,rad={height}",
                    arrowstyle="-",
                    linewidth=0.48 + 0.95 * value / max_edge,
                    color=edge_cmap(norm(value)),
                    alpha=0.9,
                )
            )
    diag = np.diag(matrix)
    max_diag = max(1, int(diag.max()))
    for i, x in enumerate(xs):
        size = 35 + 65 * int(diag[i]) / max_diag
        color = "#f4a259" if i == 0 else ("#0b5d7a" if int(diag[i]) >= 9 else "#2d9caa")
        axn.scatter([x], [y], s=size, color=color, edgecolor="white", linewidth=0.9, zorder=10)
        axn.text(x, y, str(i), ha="center", va="center", fontsize=5.9, weight="bold", color="white" if int(diag[i]) >= 9 else "#102a33", zorder=11)
    axn.text(0.02, 0.78, "(b) Cross-task reuse graph", fontsize=8.5, color="#202b30")
    axn.text(0.02, 0.07, "Arc width/color encodes co-use count", fontsize=6.3, color="#465a63")
    axn.set_xlim(0.02, 0.98)
    axn.set_ylim(0.02, 0.86)

    out_base = OUT / "embodied_ego_task_pair_shared_twopanel"
    fig.savefig(out_base.with_suffix(".png"), dpi=450)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    matrix = load_matrix()
    save_heatmap(matrix)
    save_network(matrix)
    save_two_panel(matrix)
    print("wrote refined figure candidates to", OUT)


if __name__ == "__main__":
    main()
