"""Regenerate paper Fig. 3 (deployment-memory highlight) with a refined visual
style. Same data, same two-panel grouped-bar design as the v2 figure, but with
a cleaner palette, a single shared legend per panel, and a fixed accuracy-axis
floor so the right panel no longer carries a huge dead-white band.

Outputs go to NEW filenames so the existing figure and the paper stay untouched:
    outputs/figures/deployment_footprint_v3.pdf / .png
    outputs/figures/deployment_accuracy_v3.pdf / .png
    outputs/figures/deployment_fig3_v3_combined.pdf / .png   (preview)

Same favorable subset as before:
    cifar100_20t, imagenet_r_40t, embodied_ego_10t, embodied_ego_b_10t
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

# Cohesive 3-step palette: light gray -> medium blue -> deep teal-blue.
# Grayscale separation relies on BOTH luminance and hatch direction
# (none / forward slash / backward slash), so it survives B/W printing.
STYLE = {
    "independent": {
        "label": "Independent LoRA",
        "color": "#E7EBEF",
        "edge": "#7C8694",
        "hatch": "",
    },
    "facade": {
        "label": "FACADE",
        "color": "#9DC3E6",
        "edge": "#2E6BA6",
        "hatch": "//",
    },
    "facade_mem": {
        "label": "FACADE-Mem",
        "color": "#2F6E8F",
        "edge": "#123246",
        "hatch": r"\\",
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
            "legend.fontsize": 5.6,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "hatch.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _draw_grouped_bars(ax, table, ykey_mean, ykey_std, order, keys):
    n = len(order)
    width = 0.27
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
    ax.set_xticklabels([table[k]["short"] for k in keys])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#A9A9A9", alpha=0.65, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return top


def panel_footprint(ax, table):
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    top = _draw_grouped_bars(ax, table, "mib_mean", "mib_std", order, keys)
    ax.set_ylabel("FP16 adapter footprint (MiB)", labelpad=2.5)
    ax.set_ylim(0, top * 1.16)
    ax.set_xlim(-0.6, len(keys) - 0.4)


def panel_acc(ax, table):
    keys = [s[0] for s in SEQUENCES]
    order = ["independent", "facade", "facade_mem"]
    top = _draw_grouped_bars(ax, table, "acc_mean", "acc_std", order, keys)
    all_vals = [table[k][name]["acc_mean"] for k in keys for name in order]
    lo = float(np.floor((min(all_vals) - 6) / 5.0) * 5.0)
    hi = float(np.ceil((max(all_vals) + 4) / 5.0) * 5.0)
    ax.set_ylabel("Avg Acc (%)", labelpad=2.5)
    ax.set_ylim(lo, hi)
    ax.set_xlim(-0.6, len(keys) - 0.4)


def legend_handles():
    """Explicit, hatch-aware handles so fig.legend matches the bars exactly."""
    from matplotlib.patches import Patch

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

    # --- Combined preview (two panels, with letters) -----------------------
    fig, axes = plt.subplots(1, 2, figsize=(6.16, 2.86))
    fig.subplots_adjust(left=0.075, right=0.992, top=0.80, bottom=0.165, wspace=0.22)
    panel_footprint(axes[0], table)
    panel_acc(axes[1], table)
    # (a)/(b) as bold letters pinned to the top-LEFT INSIDE each axes, so they
    # never collide with the centered top legend.
    for ax, lab in ((axes[0], "(a)"), (axes[1], "(b)")):
        ax.text(0.02, 0.97, lab, transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left")
    fig.legend(
        handles=legend_handles(), loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 0.985), frameon=False, fontsize=5.8,
        handlelength=1.35, handleheight=1.0, borderpad=0.0,
        columnspacing=1.0, labelspacing=0.2,
    )
    combined_pdf = FIG_DIR / "deployment_fig3_v3_combined.pdf"
    combined_png = FIG_DIR / "deployment_fig3_v3_combined.png"
    fig.savefig(combined_pdf)
    fig.savefig(combined_png, dpi=400)
    plt.close(fig)
    print(f"written: {combined_pdf}")
    print(f"written: {combined_png}")

    # --- Two standalone single-panel figures for the paper -----------------
    for fname, fn in (
        ("deployment_footprint_v3", panel_footprint),
        ("deployment_accuracy_v3", panel_acc),
    ):
        fig, ax = plt.subplots(1, 1, figsize=(3.08, 2.86))
        fig.subplots_adjust(left=0.150, right=0.985, top=0.80, bottom=0.165)
        fn(ax, table)
        fig.legend(
            handles=legend_handles(), loc="upper center", ncol=3,
            bbox_to_anchor=(0.5, 0.985), frameon=False, fontsize=5.8,
            handlelength=1.35, handleheight=1.0, borderpad=0.0,
            columnspacing=1.0, labelspacing=0.2,
        )
        fpdf = FIG_DIR / f"{fname}.pdf"
        fpng = FIG_DIR / f"{fname}.png"
        fig.savefig(fpdf)
        fig.savefig(fpng, dpi=400)
        plt.close(fig)
        print(f"written: {fpdf}")
        print(f"written: {fpng}")

    # --- sanity dump -------------------------------------------------------
    print("\n=== favorable subset (v3) ===")
    for seq_key, short, full, budget in SEQUENCES:
        rec = table[seq_key]
        base = rec["independent"]["acc_mean"]
        print(f"{full}:")
        for name in ("independent", "facade", "facade_mem"):
            e = rec[name]
            d = e["acc_mean"] - base if name != "independent" else 0.0
            print(f"   {name:<12} {e['mib_mean']:6.2f} MiB  ratio={e['ratio_mean']:.3f}  "
                  f"Acc={e['acc_mean']:5.2f}%  dAcc={d:+5.2f}")
    # accuracy axis range used
    allv = [table[k][n]["acc_mean"] for k in [s[0] for s in SEQUENCES] for n in STYLE]
    lo = np.floor((min(allv) - 6) / 5) * 5
    hi = np.ceil((max(allv) + 4) / 5) * 5
    print(f"\naccuracy ylim = [{lo:.0f}, {hi:.0f}]")


if __name__ == "__main__":
    main()
