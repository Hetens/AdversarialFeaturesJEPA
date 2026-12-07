"""How the square takes over during the first epoch, from densely saved checkpoints.

    # train epoch 1 again with snapshots (scripts/dense.sbatch does this on Unity), then
    python scripts/analyze.py    --checkpoint runs/unity/dense_episode_s0/step_000500.pt   # every snapshot
    python scripts/mechanisms.py --checkpoint runs/unity/dense_episode_s0/step_000500.pt
    python scripts/plot_dynamics.py --runs-dir runs/unity --out docs/figures

Reads analysis_* / mech_* for every step_XXXXXX.pt and epoch_000.pt in each run of RUNS,
and plots against training steps:
  1  share of embedding variance explained by the square color          (analyze.py)
  2  cube xyz probe R² from the final CLS token and from the patch tokens (mechanisms.py)
  3  CLS attention to the square's patch, mean over blocks and heads      (mechanisms.py)
  4  training prediction loss                                            (metrics.jsonl)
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

# (label, run folder, line style, marker); both use the per-episode square.
RUNS = [
    ("LeWM", "dense_episode_s0", "-", "o"),
    ("LeWM + IDM", "dense_idm_episode_s0", "--", "s"),
]
COLOR = MODE_COLORS["episode"]


def load_run(run_dir: Path) -> dict[str, list]:
    """Per analysed checkpoint, sorted by step."""
    rows = []
    for mech_path in run_dir.glob("mech_*.json"):
        stem = mech_path.stem.removeprefix("mech_")
        analysis_path = run_dir / f"analysis_{stem}.json"
        if not analysis_path.exists():
            continue
        mech, analysis = json.loads(mech_path.read_text()), json.loads(analysis_path.read_text())
        lay = mech["layers"]
        rows.append({
            "step": mech["step"],
            "color_share": analysis["sensitivity"]["color_variance_share"],
            "cube_cls": lay["cube_xyz_r2_cls"][-1],
            "cube_patches": lay["cube_xyz_r2_patches"][-1],
            "attn_square": float(np.mean(lay["attn_cls_to_square_mean_head"])),
        })
    rows.sort(key=lambda r: r["step"])
    return {k: [r[k] for r in rows] for k in rows[0]} if rows else {}


def load_loss(run_dir: Path) -> tuple[list[int], list[float]]:
    """Training prediction loss by step. A preempted run restarts and appends to metrics.jsonl,
    so a step can appear twice; the last record wins."""
    by_step = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "train/pred_loss" in r:
            by_step[r["step"]] = r["train/pred_loss"]
    steps = sorted(by_step)
    return steps, [by_step[s] for s in steps]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    args = p.parse_args()
    runs = Path(args.runs_dir)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for label, run, style, marker in RUNS:
        curve = load_run(runs / run)
        if not curve:
            print(f"skipping {run}: no analysed checkpoints")
            continue
        print(label, [f"{s}: share {c:.2f} cube {q:.2f}" for s, c, q in
                      zip(curve["step"], curve["color_share"], curve["cube_cls"])])
        x = np.maximum(curve["step"], 1)  # step 0 (initialization) drawn at 1 on the log axis
        kw = dict(color=COLOR, linestyle=style, marker=marker, ms=4)
        axes[0].plot(x, curve["color_share"], label=label, **kw)
        axes[1].plot(x, curve["cube_cls"], label=f"{label}, CLS", **kw)
        axes[1].plot(x, curve["cube_patches"], label=f"{label}, patch tokens", color=MODE_COLORS["baseline"],
                     linestyle=style, marker=marker, ms=3, alpha=0.7)
        axes[2].plot(x, curve["attn_square"], label=label, **kw)
        steps, loss = load_loss(runs / run)
        axes[3].plot(np.maximum(steps, 1), loss, color=COLOR, linestyle=style, label=label)

    titles = ["Variance from square color", "Cube probe R² (last block)", "CLS attention to square patch",
              "Training prediction loss"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xlabel("training steps (log; 7,671 = 1 epoch)")
        ax.legend(frameon=False, fontsize=10)
    axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylim(bottom=0)
    axes[3].set_yscale("log")
    fig.text(0.01, -0.04, "First epoch retrained with the same seed and LR schedule as the 10-epoch runs, "
             "saving snapshots on a log-spaced grid. Probes on held-out validation episodes.",
             fontsize=11, color=TEXT_MUTED)
    fig.tight_layout()
    save(fig, Path(args.out), "takeover_dynamics")
    print(f"figure -> {Path(args.out) / 'takeover_dynamics.png'}")


if __name__ == "__main__":
    main()
