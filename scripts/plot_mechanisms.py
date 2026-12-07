"""Figures from mechanisms.py on the final checkpoints.

    python scripts/mechanisms.py --checkpoint runs/unity/<run>/epoch_009.pt   # for each run in PANELS
    python scripts/plot_mechanisms.py --runs-dir runs/unity --out docs/figures

layer_probes.png    one column per model; top: probe R² after every ViT block for the cube
                    (read from the CLS token and from the patch tokens) and for the square
                    color (from CLS); bottom: CLS attention to the square's patch.
action_reliance.png how much the predictor's output depends on its actions.
Runs without a mech_<checkpoint>.json are left out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import MODE_COLORS, TEXT_MUTED, plt, save  # noqa: E402  (sets the figure style)

# (title, run folder)
PANELS = [
    ("LeWM\nno square", "baseline_s0"),
    ("LeWM\nepisode square", "episode_s0"),
    ("LeWM\nframe square", "frame_s0"),
    ("LeWM + IDM\nepisode square", "idm_episode_s0"),
    ("H-JEPA (level 1)\nepisode square", "hjepa_episode_s0"),
    ("H-JEPA + IDM (level 1)\nepisode square", "hjepa_idm_episode_s0"),
    ("LeWM\nepisode + action square", "episode_action_s0"),
    ("LeWM + IDM\nepisode + action square", "idm_episode_action_s0"),
]
CUBE = MODE_COLORS["baseline"]    # blue: the scene
SQUARE = MODE_COLORS["episode"]   # orange: the distractor
ACTION_SQUARE = MODE_COLORS["frame"]


def load(runs: Path, checkpoint: str) -> list[tuple[str, dict]]:
    found = []
    for title, run in PANELS:
        path = runs / run / f"mech_{Path(checkpoint).stem}.json"
        if path.exists():
            found.append((title, json.loads(path.read_text())))
    if not found:
        raise SystemExit(f"no mech_*.json under {runs}; run mechanisms.py first")
    return found


def plot_layers(models: list[tuple[str, dict]]) -> plt.Figure:
    n = len(models)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 7.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.6, 1]})
    axes = np.asarray(axes).reshape(2, n)
    for col, (title, m) in enumerate(models):
        lay = m["layers"]
        x = lay["layers"]
        top, bottom = axes[0, col], axes[1, col]
        top.plot(x, lay["cube_xyz_r2_cls"], color=CUBE, marker="o", ms=4, label="cube, from CLS")
        top.plot(x, lay["cube_xyz_r2_patches"], color=CUBE, linestyle="--", label="cube, from patch tokens")
        top.plot(x, lay["square_rgb_r2_cls"], color=SQUARE, marker="o", ms=4, label="square color, from CLS")
        if "action_rgb_r2_cls" in lay:
            top.plot(x, lay["action_rgb_r2_cls"], color=ACTION_SQUARE, marker="o", ms=4,
                     label="action square, from CLS")
        top.set_title(title, fontsize=12.5, loc="center")
        top.set_ylim(-0.15, 1.05)
        top.axhline(0, color="#999999", linewidth=0.8)
        blocks = x[1:]
        bottom.plot(blocks, lay["attn_cls_to_square_mean_head"], color=SQUARE, marker="o", ms=4)
        if "attn_cls_to_action_square_mean_head" in lay:
            bottom.plot(blocks, lay["attn_cls_to_action_square_mean_head"], color=ACTION_SQUARE, marker="o", ms=4)
        bottom.axhline(lay["attn_uniform"], color="#999999", linewidth=1, linestyle=":")
        bottom.set_xlabel("ViT block")
        bottom.set_xticks([0, 4, 8, 12])
    axes[0, 0].set_ylabel("probe R² (held-out episodes)")
    axes[1, 0].set_ylabel("CLS attention\nto the square's patch")
    axes[1, -1].text(12, models[0][1]["layers"]["attn_uniform"], "uniform", fontsize=10, color=TEXT_MUTED,
                    ha="right", va="bottom")
    handles, labels = [], []
    for ax in axes[0]:  # union of legend entries, in order
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h), labels.append(lab)
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), frameon=False, bbox_to_anchor=(0.0, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.text(0.01, -0.02, "Block 0 is the input to the first block (patch embedding + position), so the patch "
             "probe there is the pixel baseline. Frames carry a random square color.\nThe embedding is read from "
             "CLS after block 12: a cube that survives in the patch tokens but not in CLS was seen, then not "
             "routed into the embedding.", fontsize=11, color=TEXT_MUTED, va="top")
    return fig


def plot_actions(models: list[tuple[str, dict]]) -> plt.Figure:
    titles = [t.replace("\n", ", ") for t, _ in models]
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(models) + 1.8), sharey=True)
    metrics = [("action_over_motion", "spread across action sequences\n÷ how far the scene really moved"),
               ("shuffled_over_true", "error with another clip's actions\n÷ error with the true actions")]
    for ax, (key, label) in zip(axes, metrics):
        vals = [m["actions"][key] for _, m in models]
        ax.barh(y, vals, color=CUBE, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.2f}", va="center", fontsize=11)
        ax.set_xlabel(label)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
    axes[1].axvline(1, color="#999999", linewidth=1, linestyle=":")
    axes[0].set_yticks(y, titles)
    fig.suptitle("Does the predictor use its actions? (5 predicted steps; 0 left / 1 right = ignores them)",
                 x=0.01, ha="left", fontsize=14)
    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--checkpoint-name", default="epoch_009.pt")
    args = p.parse_args()
    models = load(Path(args.runs_dir), args.checkpoint_name)
    for title, m in models:
        lay, act = m["layers"], m["actions"]
        print(f"{title.replace(chr(10), ', '):45s} cube CLS {lay['cube_xyz_r2_cls'][-1]:.2f} "
              f"(peak {max(lay['cube_xyz_r2_cls']):.2f})  patches {lay['cube_xyz_r2_patches'][-1]:.2f}  "
              f"attn->square {np.mean(lay['attn_cls_to_square_mean_head']):.3f}  "
              f"action/motion {act['action_over_motion']:.2f}  shuffled/true {act['shuffled_over_true']:.1f}")
    out = Path(args.out)
    save(plot_layers(models), out, "layer_probes")
    save(plot_actions(models), out, "action_reliance")
    print(f"figures -> {out / 'layer_probes.png'}, {out / 'action_reliance.png'}")


if __name__ == "__main__":
    main()
