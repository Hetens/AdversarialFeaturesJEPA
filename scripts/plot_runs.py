"""Figures comparing the baseline / episode / frame runs of every model.

    python scripts/plot_runs.py --runs-dir runs/unity --out docs/figures

Reads, for each run folder <prefix><mode>_s<seed>/ under --runs-dir:
  metrics.jsonl                 training curves
  analysis_[l2_]epoch_009.json  probes and square sensitivity (scripts/analyze.py)
  eval_dataset_*epoch_009.json  planning success (scripts/eval.py)

and writes each figure as a 300 dpi PNG and a vector PDF:
  square_modes     what the three square modes look like
  training_curves  LeWM losses: the episode arm's low loss is the warning sign
  probes           LeWM linear probes, square sensitivity and rollout error
  planning         LeWM planning success and final distances
  comparison       LeWM vs H-JEPA, with and without IDM (the main result)

A figure is skipped when any of its input files is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter, PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import MODE_COLORS, MODE_LABELS, MODES, TEXT_MUTED, label_bars, plt, save  
from DataLoading.clip_dataset import square_colors, stamp_square  
from scripts.train import load_split  

CKPT = "epoch_009"
N_TASKS = 100  # dataset-goal tasks per planning eval
BAR_EDGE = dict(edgecolor="white", linewidth=1.5)  # thin white gap between neighbouring bars


# ----------------------------------------------------------------------------- reading results


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_metrics(path: Path) -> tuple[list[dict], list[dict]]:
    """Split metrics.jsonl into (train rows, val rows)."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if "train/loss" in r], [r for r in rows if "val/loss" in r]


def smooth(y: np.ndarray, k: int = 25) -> np.ndarray:
    """Moving average over k points (shorter output: only full windows)."""
    return np.convolve(y, np.ones(k) / k, mode="valid") if len(y) > k else y


def ci95(rate: np.ndarray, n: int = N_TASKS) -> np.ndarray:
    """Half-width of the normal-approximation 95% interval for a success rate."""
    return 1.96 * np.sqrt(rate * (1 - rate) / n)


def grouped_bars(ax: plt.Axes, values: dict[str, np.ndarray], errors: dict[str, np.ndarray] | None = None,
                 width: float = 0.26) -> dict:
    """Draw one group per x position with a bar per square mode. Returns {mode: bar container}."""
    x = np.arange(len(next(iter(values.values()))))
    bars = {}
    for i, mode in enumerate(MODES):
        yerr = None if errors is None else errors[mode]
        bars[mode] = ax.bar(x + (i - 1) * width, values[mode], width, yerr=yerr, color=MODE_COLORS[mode],
                            label=MODE_LABELS[mode], error_kw=dict(ecolor="#555555", elinewidth=1.2, capsize=3),
                            **BAR_EDGE)
    return bars


def plain_log_axis(ax: plt.Axes) -> None:
    """Log-scale y axis with tick labels written as 0.01 rather than 10^-2."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))  # ticks at 0.01, 0.02, 0.05, 0.1, ...
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def mode_legend(ax: plt.Axes, **kwargs) -> None:
    ax.legend(ncol=3, handlelength=1.2, columnspacing=1.2, **kwargs)


# ----------------------------------------------------------------------------- figures


def plot_square_modes(runs: Path, seed: int) -> plt.Figure:
    """Four frames of one training clip under each square mode."""
    cfg = read_json(runs / f"baseline_s{seed}" / "config.json")["train"]
    data = load_split(cfg["dataset"], REPO_ROOT / "Data" / "ogbench", "val")
    idx = 1001 * 3 + np.arange(0, 20, 5)  # 4 model steps (frameskip 5) from val episode 3

    fig, axes = plt.subplots(3, len(idx), figsize=(2.4 * len(idx), 7.6), gridspec_kw=dict(hspace=0.08, wspace=0.05))
    for row, mode in enumerate(MODES):
        frames = data["observations"][idx]  # fancy indexing copies, so stamping is safe
        colors = square_colors(data, mode, seed + 1)
        if colors is not None:
            stamp_square(frames, colors[idx], cfg["square_size"])
        for col, frame in enumerate(frames):
            ax = axes[row, col]
            ax.imshow(frame)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"t + {5 * col}" if col else "t", loc="center", fontsize=13, fontweight="normal")
        axes[row, 0].set_ylabel(MODE_LABELS[mode], fontsize=14, color=MODE_COLORS[mode], fontweight="bold")
    fig.suptitle("One training clip under each square mode", x=0.12, ha="left", fontsize=15, fontweight="bold")
    return fig


def plot_training_curves(runs: Path, seed: int) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for mode in MODES:
        train, val = read_metrics(runs / f"{mode}_s{seed}" / "metrics.jsonl")
        steps = np.array([r["step"] for r in train])
        for ax, key in zip(axes[:2], ("train/pred_loss", "train/sigreg_loss")):
            y = smooth(np.array([r[key] for r in train]))
            ax.plot(steps[len(steps) - len(y):], y, color=MODE_COLORS[mode], label=MODE_LABELS[mode])
        axes[2].plot([r["epoch"] + 1 for r in val], [r["val/pred_loss"] for r in val],
                     "o-", color=MODE_COLORS[mode], label=MODE_LABELS[mode])

    titles = ("Train prediction loss (MSE)", "Train SIGReg loss", "Validation prediction loss")
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        plain_log_axis(ax)
    axes[0].set_xlabel("training step")
    axes[1].set_xlabel("training step")
    axes[2].set_xlabel("epoch")
    axes[0].legend()
    axes[2].annotate("episode square: 3x lower loss,\nbecause the color is easy to predict",
                     xy=(0.97, 0.97), xycoords="axes fraction", ha="right", va="top",
                     fontsize=11, color=TEXT_MUTED)
    fig.tight_layout()
    return fig


def plot_probes(runs: Path, seed: int) -> plt.Figure:
    analyses = {m: read_json(runs / f"{m}_s{seed}" / f"analysis_{CKPT}.json") for m in MODES}
    probe_keys = [("cube_xyz_r2_clean", "cube xyz\nno square"), ("cube_xyz_r2_square", "cube xyz\nwith square"),
                  ("arm_joints_r2_clean", "arm joints\nno square"), ("arm_joints_r2_square", "arm joints\nwith square"),
                  ("square_rgb_r2", "square\nRGB")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [3, 1.1, 1.5]})

    # Linear probes (R^2 can be negative: worse than predicting the mean)
    ax = axes[0]
    grouped_bars(ax, {m: np.array([analyses[m]["probes"][k]["mean"] for k, _ in probe_keys]) for m in MODES})
    ax.set_xticks(np.arange(len(probe_keys)), [label for _, label in probe_keys])
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_ylim(-0.1, 1.15)
    ax.set_title("Linear probe R² on held-out episodes")
    mode_legend(ax, loc="upper center")

    # Share of embedding variance due to the square's color
    ax = axes[1]
    shares = [analyses[m]["sensitivity"]["color_variance_share"] for m in MODES]
    bars = ax.bar([MODE_LABELS[m].replace(" ", "\n") for m in MODES], shares,
                  color=[MODE_COLORS[m] for m in MODES], width=0.65, **BAR_EDGE)
    label_bars(ax, bars)
    ax.set_ylim(0, 1.1)
    ax.set_title("Variance from\nsquare color")

    # Multi-step rollout error relative to "copy the first embedding"
    ax = axes[2]
    for mode in MODES:
        r = analyses[mode]["rollout"]["model_over_copy_per_step"]
        ax.plot(range(1, len(r) + 1), r, "o-", color=MODE_COLORS[mode], label=MODE_LABELS[mode])
    plain_log_axis(ax)
    ax.set_xlabel("predicted block (5 env steps each)")
    ax.set_title("Rollout error / copy error")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_planning(runs: Path, seed: int) -> plt.Figure:
    evals = {m: read_json(runs / f"{m}_s{seed}" / f"eval_dataset_{CKPT}.json") for m in MODES}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})

    ax = axes[0]
    rates = np.array([evals[m]["success_rate"] for m in MODES])
    n = np.array([len(evals[m]["episodes"]) for m in MODES])
    bars = ax.bar([MODE_LABELS[m].replace(" ", "\n") for m in MODES], rates, yerr=ci95(rates, n), width=0.65,
                  color=[MODE_COLORS[m] for m in MODES], error_kw=dict(ecolor="#555555", capsize=4), **BAR_EDGE)
    label_bars(ax, bars, errors=ci95(rates, n))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Planning success (95% CI)")

    ax = axes[1]
    keys = ["cube_dist_start", "cube_dist_end", "gripper_dist_start", "gripper_dist_end"]
    grouped_bars(ax, {m: np.array([100 * evals[m][f"mean_{k}"] for k in keys]) for m in MODES})
    ax.axhline(4, color="#555555", linestyle="--", linewidth=1)
    ax.annotate("4 cm success radius", (3.45, 4), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=11, color=TEXT_MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_ylim(0, 23.5)  # headroom for the legend above the tallest bars
    ax.set_xticks(np.arange(4), ["cube\nstart", "cube\nend", "gripper\nstart", "gripper\nend"])
    ax.set_ylabel("cm to goal position")
    ax.set_title("Mean distance to goal")
    mode_legend(ax, loc="upper left")
    fig.tight_layout()
    return fig


# Planning results in the comparison figure: (label, run prefix, eval file stem).
# Flat planners first (the 2 x 2 of hierarchy x IDM), then H-JEPA's hierarchical planners.
FLAT_PLANNERS = [
    ("LeWM", "", "eval_dataset"),
    ("LeWM\n+ IDM", "idm_", "eval_dataset"),
    ("H-JEPA", "hjepa_", "eval_dataset_flat"),
    ("H-JEPA\n+ IDM", "hjepa_idm_", "eval_dataset_flat"),
]
HIER_PLANNERS = [
    ("H-JEPA\nhier", "hjepa_", "eval_dataset_hier"),
    ("H-JEPA\n+ IDM hier", "hjepa_idm_", "eval_dataset_hier"),
    ("H-JEPA\nL2 cost", "hjepa_", "eval_dataset_l2_project"),          # optional: shown when present
    ("H-JEPA\n+ IDM L2 cost", "hjepa_idm_", "eval_dataset_l2_project"),  # optional: shown when present
]
# Encoders in the probe panels: (label, run prefix, analysis tag: "" = level 1, "l2_" = level 2).
ENCODERS = [
    ("LeWM", "", ""),
    ("LeWM\n+ IDM", "idm_", ""),
    ("H-JEPA\nL1", "hjepa_", ""),
    ("H-JEPA\nL2", "hjepa_", "l2_"),
    ("H-JEPA\n+ IDM L1", "hjepa_idm_", ""),
    ("H-JEPA\n+ IDM L2", "hjepa_idm_", "l2_"),
]


def plot_comparison(runs: Path, seed: int) -> plt.Figure | None:
    def eval_path(prefix: str, stem: str, mode: str) -> Path:
        return runs / f"{prefix}{mode}_s{seed}" / f"{stem}_{CKPT}.json"

    def have(prefix: str, stem: str) -> bool:
        return all(eval_path(prefix, stem, m).exists() for m in MODES)

    if not all(have(p, s) for _, p, s in FLAT_PLANNERS + HIER_PLANNERS[:2]):
        return None
    planners = FLAT_PLANNERS + [h for h in HIER_PLANNERS if have(h[1], h[2])]
    success = {m: np.array([read_json(eval_path(p, s, m))["success_rate"] for _, p, s in planners]) for m in MODES}
    analyses = {m: [read_json(runs / f"{p}{m}_s{seed}" / f"analysis_{tag}{CKPT}.json") for _, p, tag in ENCODERS]
                for m in MODES}

    fig, axes = plt.subplots(1, 3, figsize=(22, 5.8), gridspec_kw={"width_ratios": [len(planners) / 3, 1.25, 1.25]})

    # Panel 1: planning success
    ax = axes[0]
    bars = grouped_bars(ax, success, {m: ci95(success[m]) for m in MODES})
    label_bars(ax, bars["episode"], errors=ci95(success["episode"]))  # the episode arm carries the story: 6% -> 60%, 2% -> 59%
    split = len(FLAT_PLANNERS) - 0.5
    ax.axvline(split, color="#bbbbbb", linestyle=":", linewidth=1.2)
    ax.text(split - 0.1, 0.96, "level-1 planner", ha="right", fontsize=11, color=TEXT_MUTED)
    ax.text(split + 0.1, 0.96, "planners that use level 2", ha="left", fontsize=11, color=TEXT_MUTED)
    ax.set_xticks(np.arange(len(planners)), [label for label, _, _ in planners])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Planning success on the same 100 tasks (95% CI)")
    mode_legend(ax, loc="upper left", bbox_to_anchor=(0, 0.93))

    # Panels 2 and 3: what the encoder keeps
    x_labels = [label for label, _, _ in ENCODERS]
    panels = [
        (axes[1], "Variance from square color", lambda a: a["sensitivity"]["color_variance_share"], (0, 1.1)),
        (axes[2], "Cube position probe R²", lambda a: a["probes"]["cube_xyz_r2_square"]["mean"], (-0.15, 1.1)),
    ]
    for ax, title, metric, ylim in panels:
        bars = grouped_bars(ax, {m: np.array([metric(a) for a in analyses[m]]) for m in MODES})
        ax.set_xticks(np.arange(len(ENCODERS)), x_labels, fontsize=10.5)
        ax.set_ylim(*ylim)
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_title(title)
        # Label only the bars that tell the story: big color shares, negative R².
        for bar in bars["episode"]:
            value = bar.get_height()
            if value > 0.5 or value < 0:
                label_bars(ax, [bar], fmt="{:.2f}")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    runs, out = Path(args.runs_dir), Path(args.out)

    figures = {
        "square_modes": plot_square_modes,
        "training_curves": plot_training_curves,
        "probes": plot_probes,
        "planning": plot_planning,
        "comparison": plot_comparison,
    }
    for name, make in figures.items():
        try:
            fig = make(runs, args.seed)
        except FileNotFoundError as e:
            print(f"skip {name}: missing {e.filename}")
            continue
        if fig is None:
            print(f"skip {name}: missing eval results")
            continue
        save(fig, out, name)
        print(f"{name} -> {out / name}.png/.pdf")


if __name__ == "__main__":
    main()
