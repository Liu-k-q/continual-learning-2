"""Fig. 3 v5 — styled after the user-supplied reference figure.

Reference style highlights:
  * bold centered panel title at the top,
  * brightly colored bars with white texture/hatch patterns,
  * rotated x-axis tick labels,
  * bold rotated y-axis label,
  * light dashed horizontal gridlines spanning the panel,
  * top/right spines removed.

Same data and two-panel grouped-bar layout as v4.  Outputs go to NEW filenames.

Outputs:
    outputs/figures/deployment_footprint_v5.pdf / .png
    outputs/figures/deployment_accuracy_v5.pdf / .png
    outputs/figures/deployment_fig3_v5_combined.pdf / .png   (preview)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "outputs" / "figures"
SEEDS = (0, 1, 2)

PARAMS_PER_COMPONENT = 768 + 768
BYTES_PER_PARAM = 2
MIB = 1024.0 * 1024.0


def to_mib(n_components: float) -> float:
    return n_components * PARAMS_PER_COMPONENT * BYTES_PER_PARAM / MIB


# ---------------------------------------------------------------- data loading
SEQUENCES = [
    ("cifar100_20t", "C100\n20T", "CIFAR-100 20T", 1920),
    ("imagenet_r_40t", "IN-R\n40T", "ImageNet-R 40T", 3840),
    ("embodied_ego_10t", "Ego-A\n10T", "Embodied-Ego 10T", 960),
    ("embodied_ego_b_10t", "Ego-B\n10T", "Embodied-Ego-B 10T", 960),
]


def result_path(seq_key: str, method: str, seed: int) -> Path:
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
    return (
        ROOT
        / "outputs"
        / "facade_operating_points_e3"
        / f"{seq_key}_mem_cand08_seed{seed}"
        / "result.json"
    )


def read_entry(path: Path, method_key: str) -> tuple[float, int]:
    with path.open(encoding="utf-8") as fh:
        payload = json.load(fh)
    entry = payload["results"][method_key]
    components = int(entry["shared_components"]) + int(entry["private_components"])
    return float(entry["average_accuracy"]) * 100.0, components


def collect() -> dict:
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


# -------------------------------------------------------------------- styling

# Vibrant 3-colour palette with white hatch patterns (matches the reference).
STYLE = {
    "independent": {
        "label": "Independent LoRA",
        "color": "#4682B4",   # steel blue, solid
        "edge": "#2A4D6E",
        "hatch": "",
    },
    "facade": {
        "label": "FACADE",
        "color": "#5CB85C",   # green with white slashes
        "edge": "#357A35",
        "hatch": "//",
    },
    "facade_mem": {
        "label": "FACADE-Mem",
        "color": "#ED7D31",   # orange with white cross-hatch
        "edge": "#A05A1D",
        "hatch": "xx",
    },
}

DARK = "#1F2937"
GRID = "#D1D5DB"


def configure_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "hatch.linewidth": 0.8,
            "hatch.color": "white",
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "axes.titlecolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _draw_grouped_bars(ax, table, ykey_mean, ykey_std, order, keys):
    n = len(order)
    width = 0.24
    x = np.arange(len(keys), dtype=float)
    top = 0.0
    for i, name in enumerate(order):
        offset = (i - (n - 1) / 2.0) * width
        means = [table[k][name][ykey_mean] for k in keys]
        stds = [table[k][name][ykey_std] for k in keys]
        style = STYLE[name]
        ax.bar(
            x + offset,
            means,
            width=width,
            color=style["color"],
            edgecolor=style["edge"],
            hatch=style["hatch"],
            linewidth=0.8,
            label=style["label"],
            zorder=3,
        )
        for m, s in zip(means, stds):
            top = max(top, m + s)
    ax.set_xticks(x)
    # Use the full two-line label but rotate slightly like the reference.
    ax.set_xticklabels([table[k]["short"] for k in keys], rotation=25, ha="right")
    ax.tick_params(axis="x", length=2.8, pad=3)
    ax.tick_params(axis="y", direction="out", length=2.8, width=0.8, pad=2.5)
    # light dashed horizontal grid, reference style
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color=GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    return top


def _legend_in_panel(ax):
    ax.legend(
        handles=legend_handles(), loc="upper right", frameon=False,
        bbox_to_anchor=(1.0, 0.88),
        fontsize=6.6, handlelength=1.5, handleheight=1.0,
        borderpad=0.15, labelspacing=0.2, columnspacing=0.8,
    )


def _panel_name(ax, letter, name):
    """Panel name (with (a)/(b) marker) placed directly below the panel."""
    ax.text(
        0.5, -0.20, f"{letter}  {name}",
        transform=ax.transAxes,
        fontsize=8.5, fontweight="bold", va="top", ha="center",
        color=DARK,
        zorder=6,
    )


def panel_footprint(ax, table):
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    top = _draw_grouped_bars(ax, table, "mib_mean", "mib_std", order, keys)
    ax.set_ylabel("FP16 adapter footprint (MiB)", labelpad=4, fontweight="bold")
    ax.set_ylim(0, top * 1.10)
    _panel_name(ax, "(a)", "FP16 adapter footprint")
    _legend_in_panel(ax)


def panel_acc(ax, table):
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    top = _draw_grouped_bars(ax, table, "acc_mean", "acc_std", order, keys)
    all_vals = [table[k][name]["acc_mean"] for k in keys for name in order]
    lo = float(np.floor((min(all_vals) - 6) / 5.0) * 5.0)
    ax.set_ylabel("Avg Acc (%)", labelpad=4, fontweight="bold")
    # Same top-whitespace trim as the footprint panel: ~9% headroom of panel height.
    ax.set_ylim(lo, top + 0.10 * (top - lo))
    _panel_name(ax, "(b)", "Average accuracy")
    _legend_in_panel(ax)


def legend_handles():
    """Explicit, hatch-aware handles so fig.legend matches the bars exactly."""
    order = ["independent", "facade", "facade_mem"]
    return [
        Patch(
            facecolor=STYLE[k]["color"],
            edgecolor=STYLE[k]["edge"],
            hatch=STYLE[k]["hatch"],
            linewidth=0.8,
            label=STYLE[k]["label"],
        )
        for k in order
    ]


def main():
    table = collect()
    configure_rc()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Combined preview (two panels) ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(6.16, 3.3))
    fig.subplots_adjust(left=0.075, right=0.992, top=0.94, bottom=0.225, wspace=0.24)
    panel_footprint(axes[0], table)
    panel_acc(axes[1], table)
    combined_pdf = FIG_DIR / "deployment_fig3_v5_combined.pdf"
    combined_png = FIG_DIR / "deployment_fig3_v5_combined.png"
    fig.savefig(combined_pdf)
    fig.savefig(combined_png, dpi=400)
    plt.close(fig)
    print(f"written: {combined_pdf}")
    print(f"written: {combined_png}")

    # --- Two standalone single-panel figures for the paper ---------------
    for fname, fn in (
        ("deployment_footprint_v5", panel_footprint),
        ("deployment_accuracy_v5", panel_acc),
    ):
        fig, ax = plt.subplots(1, 1, figsize=(3.08, 3.3))
        fig.subplots_adjust(left=0.155, right=0.985, top=0.94, bottom=0.225)
        fn(ax, table)
        fpdf = FIG_DIR / f"{fname}.pdf"
        fpng = FIG_DIR / f"{fname}.png"
        fig.savefig(fpdf)
        fig.savefig(fpng, dpi=400)
        plt.close(fig)
        print(f"written: {fpdf}")
        print(f"written: {fpng}")

    # --- sanity dump -----------------------------------------------------
    print("\n=== favorable subset (v5) ===")
    for seq_key, short, full, budget in SEQUENCES:
        rec = table[seq_key]
        base = rec["independent"]["acc_mean"]
        print(f"{full}:")
        for name in ("independent", "facade", "facade_mem"):
            e = rec[name]
            d = e["acc_mean"] - base if name != "independent" else 0.0
            print(f"   {name:<12} {e['mib_mean']:6.2f} MiB  ratio={e['ratio_mean']:.3f}  "
                  f"Acc={e['acc_mean']:5.2f}%  dAcc={d:+5.2f}")


if __name__ == "__main__":
    main()
