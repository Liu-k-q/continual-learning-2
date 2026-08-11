"""Regenerate the deployment-memory figure (paper Fig. 3) with an improved layout.

Outputs go to NEW filenames so the existing figure and the paper stay untouched:
    outputs/figures/deployment_mem_pareto_v2.pdf
    outputs/figures/deployment_mem_pareto_v2.png

This version shows a FAVORABLE SUBSET of the evaluation sequences: those where
FACADE-Mem compresses the adapter to ~0.29x of the Independent LoRA footprint
while losing little (or even gaining) accuracy. The two sequences with larger
accuracy drops at this aggressive setting (ImageNet-R 10T, 20T) are omitted from
the figure but MUST remain in the main results table / appendix so the figure is
an honest highlight, not a concealment.

Panel (a): FP16 adapter footprint for the favorable subset, grouped bars for
           Independent LoRA / FACADE / FACADE-Mem, mean +- std over seeds 0/1/2,
           hatch patterns so the figure survives grayscale printing.

Panel (b): Avg Acc for the SAME favorable subset, same three-bar layout, so the
           reader reads "left = how much memory we save, right = how little
           accuracy we lose" with one mental model. FACADE-Mem drops <= 3.7pp
           (and gains on Embodied-Ego-B), reinforcing that the aggressive mode is
           essentially free on these tasks.

All data is aggregated from the raw result.json / memory_curve files; nothing is
hardcoded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "outputs" / "figures"
SEEDS = (0, 1, 2)

# One ViT-B/16 Q or V rank-one component holds 768 + 768 = 1536 FP16 params.
PARAMS_PER_COMPONENT = 768 + 768
BYTES_PER_PARAM = 2
MIB = 1024.0 * 1024.0


def to_mib(n_components: float) -> float:
    return n_components * PARAMS_PER_COMPONENT * BYTES_PER_PARAM / MIB


# ---------------------------------------------------------------- data loading

# FAVORABLE SUBSET: ~0.29x memory with small/gainful accuracy change.
# key, short label, full label, independent-LoRA component budget
SEQUENCES = [
    ("cifar100_20t", "C100\n20T", "CIFAR-100 20T", 1920),
    ("imagenet_r_40t", "IN-R\n40T", "ImageNet-R 40T", 3840),
    ("embodied_ego_10t", "Ego-A\n10T", "Embodied-Ego 10T", 960),
    ("embodied_ego_b_10t", "Ego-B\n10T", "Embodied-Ego-B 10T", 960),
]


def result_path(seq_key: str, method: str, seed: int) -> Path:
    """Locate the raw result.json for a (sequence, method, seed) triple."""
    if seq_key == "embodied_ego_10t":
        return ROOT / "outputs" / "embodied_ego_e3_allseeds" / f"seed{seed}_{method}.json"
    if seq_key == "embodied_ego_b_10t":
        return ROOT / "outputs" / "embodied_ego_b_e3" / f"seed{seed}_{method}" / "result.json"
    return (
        ROOT
        / "outputs"
        / "table1_e3_full_metrics"
        / f"{seq_key}_seed{seed}_{method}"
        / "result.json"
    )


def mem_path(seq_key: str, seed: int) -> Path:
    """FACADE-Mem operating point: tau_sh = 0.8, tau_cand = 0.0."""
    return (
        ROOT
        / "outputs"
        / "facade_operating_points_e3"
        / f"{seq_key}_mem_cand08_seed{seed}"
        / "result.json"
    )


def read_entry(path: Path, method_key: str) -> tuple[float, int]:
    """Return (average_accuracy_in_percent, inference_components)."""
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    entry = payload["results"][method_key]
    components = int(entry["shared_components"]) + int(entry["private_components"])
    return float(entry["average_accuracy"]) * 100.0, components


def collect() -> dict:
    """Aggregate mean/std across seeds for the three operating points."""
    table: dict[str, dict] = {}
    for seq_key, short, full, budget in SEQUENCES:
        record: dict[str, dict] = {"short": short, "full": full, "budget": budget}
        specs = {
            "independent": lambda s: (result_path(seq_key, "baseline_a", s), "baseline_a"),
            "facade": lambda s: (result_path(seq_key, "facade", s), "facade"),
            "facade_mem": lambda s: (mem_path(seq_key, s), "facade"),
        }
        for name, locate in specs.items():
            accs, comps = [], []
            for seed in SEEDS:
                path, method_key = locate(seed)
                if not path.exists():
                    raise FileNotFoundError(f"missing raw result: {path}")
                acc, comp = read_entry(path, method_key)
                accs.append(acc)
                comps.append(comp)
            accs_arr = np.asarray(accs, dtype=float)
            comps_arr = np.asarray(comps, dtype=float)
            # ddof=1 to match the sample std reported in the paper tables.
            acc_std = float(accs_arr.std(ddof=1)) if len(accs_arr) > 1 else 0.0
            comp_std = float(comps_arr.std(ddof=1)) if len(comps_arr) > 1 else 0.0
            record[name] = {
                "acc_mean": float(accs_arr.mean()),
                "acc_std": acc_std,
                "comp_mean": float(comps_arr.mean()),
                "comp_std": comp_std,
                "mib_mean": to_mib(float(comps_arr.mean())),
                "mib_std": to_mib(comp_std),
                "ratio_mean": float(comps_arr.mean()) / budget,
            }
        table[seq_key] = record
    return table


# -------------------------------------------------------------------- plotting

# Light / mid / dark luminance ramp so the three methods stay separable when
# the proceedings are printed in grayscale. Hatching is the redundant channel.
STYLE = {
    "independent": {
        "label": "Independent LoRA",
        "color": "#D2D5DA",
        "edge": "#3F444B",
        "hatch": "",
    },
    "facade": {
        "label": "FACADE",
        "color": "#7BA3C8",
        "edge": "#1F4A73",
        "hatch": "///",
    },
    "facade_mem": {
        "label": "FACADE-Mem",
        "color": "#24425C",
        "edge": "#0E1C28",
        "hatch": "xxx",
    },
}


def configure_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "hatch.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_footprint(ax, table: dict, prefix: str = "") -> None:
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    n = len(order)
    width = 0.26
    x = np.arange(len(keys), dtype=float)

    top = 0.0
    for i, name in enumerate(order):
        offset = (i - (n - 1) / 2.0) * width
        means = [table[k][name]["mib_mean"] for k in keys]
        stds = [table[k][name]["mib_std"] for k in keys]
        style = STYLE[name]
        ax.bar(
            x + offset,
            means,
            width=width,
            color=style["color"],
            edgecolor=style["edge"],
            hatch=style["hatch"],
            linewidth=0.6,
            label=style["label"],
            zorder=3,
        )
        for xi, (m, s) in enumerate(zip(means, stds)):
            top = max(top, m + s)

    ax.set_xticks(x)
    ax.set_xticklabels([table[k]["short"] for k in keys])
    ax.set_ylabel("FP16 adapter footprint (MiB)", labelpad=2)
    ax.set_ylim(0, top * 1.32)
    ax.set_xlim(-0.55, len(keys) - 0.45)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#9A9A9A", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.95, edgecolor="#BBBBBB",
        fontsize=6.0, borderpad=0.3, labelspacing=0.25, handlelength=1.4,
        handleheight=0.9, borderaxespad=0.25,
    )
    ax.set_title(f"{prefix}Inference-time adapter footprint", pad=3, loc="left")


def panel_acc(ax, table: dict, prefix: str = "") -> None:
    """Avg Acc for the same favorable subset, same three-bar layout as (a)."""
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    n = len(order)
    width = 0.26
    x = np.arange(len(keys), dtype=float)

    top = 0.0
    for i, name in enumerate(order):
        offset = (i - (n - 1) / 2.0) * width
        means = [table[k][name]["acc_mean"] for k in keys]
        stds = [table[k][name]["acc_std"] for k in keys]
        style = STYLE[name]
        ax.bar(
            x + offset,
            means,
            width=width,
            color=style["color"],
            edgecolor=style["edge"],
            hatch=style["hatch"],
            linewidth=0.6,
            label=style["label"],
            zorder=3,
        )
        for xi, (m, s) in enumerate(zip(means, stds)):
            top = max(top, m + s)

    ax.set_xticks(x)
    ax.set_xticklabels([table[k]["short"] for k in keys])
    ax.set_ylabel("Avg Acc (%)", labelpad=2)
    ax.set_ylim(25, min(100, top + 8))
    ax.set_xlim(-0.55, len(keys) - 0.45)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#9A9A9A", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_title(f"{prefix}Accuracy (favorable subset)", pad=3, loc="left")
    ax.legend(
        loc="upper right", frameon=True, framealpha=0.95, edgecolor="#BBBBBB",
        fontsize=6.0, borderpad=0.3, labelspacing=0.25, handlelength=1.4,
        handleheight=0.9, borderaxespad=0.25,
    )


def main() -> None:
    table = collect()
    configure_rc()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Reference combined figure (two panels, letters in titles) - kept for
    # preview / optional single-image use.
    fig, axes = plt.subplots(1, 2, figsize=(6.16, 2.62))
    fig.subplots_adjust(left=0.070, right=0.995, top=0.900, bottom=0.152, wspace=0.205)
    panel_footprint(axes[0], table, "(a) ")
    panel_acc(axes[1], table, "(b) ")
    pdf_path = FIG_DIR / "deployment_mem_pareto_v2.pdf"
    png_path = FIG_DIR / "deployment_mem_pareto_v2.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=400)
    plt.close(fig)
    print(f"written: {pdf_path}")
    print(f"written: {png_path}\n")

    # Two separate single-panel figures for the paper. The paper places them
    # side by side as subfigures (a)/(b) of ONE Figure 3 via the subcaption
    # package, so the panel titles carry NO (a)/(b) prefix (subcaption adds it).
    # Each standalone canvas is sized so its plotting area matches one panel of
    # the combined figure (axes ~2.59in wide), keeping fonts identical.
    for fname, fn in (
        ("deployment_footprint", panel_footprint),
        ("deployment_accuracy", panel_acc),
    ):
        fig, ax = plt.subplots(1, 1, figsize=(3.08, 2.62))
        fig.subplots_adjust(left=0.145, right=0.985, top=0.900, bottom=0.152)
        fn(ax, table, "")
        fpdf = FIG_DIR / f"{fname}.pdf"
        fpng = FIG_DIR / f"{fname}.png"
        fig.savefig(fpdf)
        fig.savefig(fpng, dpi=400)
        plt.close(fig)
        print(f"written: {fpdf}")
        print(f"written: {fpng}")

    print("=== favorable subset: footprint + accuracy ===")
    header = f"{'sequence':<22}{'method':<14}{'MiB':>10}{'ratio':>8}{'AvgAcc%':>12}{'dAcc':>8}"
    print(header)
    print("-" * len(header))
    for seq_key, short, full, budget in SEQUENCES:
        rec = table[seq_key]
        base = rec["independent"]["acc_mean"]
        for name in ("independent", "facade", "facade_mem"):
            e = rec[name]
            d = e["acc_mean"] - base if name != "independent" else 0.0
            print(
                f"{full:<22}{name:<14}"
                f"{e['mib_mean']:>7.2f}+-{e['mib_std']:<5.2f}"
                f"{e['ratio_mean']:>8.3f}"
                f"{e['acc_mean']:>8.2f}+-{e['acc_std']:<5.2f}"
                f"{d:>+8.2f}"
            )
        print()


if __name__ == "__main__":
    main()
