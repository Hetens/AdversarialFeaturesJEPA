"""When does the square take over the encoder? Probe results after every training epoch.

    # first, analyse every saved epoch (about 10 s each on a laptop):
    for e in 000 001 002 003 004 005 006 007 008 009; do
        python scripts/analyze.py --checkpoint runs/unity/episode_s0/epoch_$e.pt
    done
    python scripts/plot_takeover.py --runs-dir runs/unity --out docs/figures

Reads analysis_epoch_XXX.json from each run in RUNS and plots, against epochs trained:
  left   share of embedding variance explained by the square's color
  right  cube xyz probe R² on frames with a square (how well the cube can still be read out)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import MODE_COLORS, TEXT_MUTED, plt, save  # noqa: E402  (sets the figure style)

# Both runs saw the per-episode square; they differ only in the IDM loss.
# (label, run folder, line style, marker)
RUNS = [
    ("LeWM", "episode_s0", "-", "o"),
    ("LeWM + IDM", "idm_episode_s0", "--", "s"),
]
COLOR = MODE_COLORS["episode"]


def load_curve(run_dir: Path) -> tuple[list[int], list[float], list[float]]:
    """(epochs trained, color variance share, cube R²) for every analysed epoch, in order."""
    epochs, share, cube = [], [], []
    for path in sorted(run_dir.glob("analysis_epoch_*.json")):
        a = json.loads(path.read_text())
        epochs.append(int(path.stem.split("_")[-1]) + 1)  # epoch_000 is saved after 1 epoch
        share.append(a["sensitivity"]["color_variance_share"])
        cube.append(a["probes"]["cube_xyz_r2_square"]["mean"])
    return epochs, share, cube


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    args = p.parse_args()
    runs = Path(args.runs_dir)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = [(axes[0], "Variance from square color", 1, (-0.06, 1.05)),
              (axes[1], "Cube position probe R² (square on)", 2, (-0.1, 1.05))]

    for label, run, style, marker in RUNS:
        curve = load_curve(runs / run)
        if not curve[0]:
            raise SystemExit(f"no analysis_epoch_*.json in {runs / run}; run analyze.py first")
        print(label, [f"{e}: {s:.2f} / {c:.2f}" for e, s, c in zip(*curve)])
        for ax, _, column, _ in panels:
            ax.plot(curve[0], curve[column], linestyle=style, marker=marker, color=COLOR, label=label)
            # Direct label at the right end of each line.
            ax.annotate(label, (curve[0][-1], curve[column][-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=12, color="#191919")

    for ax, title, _, ylim in panels:
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.set_xlabel("epochs trained")
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.6, 12.4)  # room for the direct labels
        ax.axhline(0, color="#999999", linewidth=0.8)
    fig.text(0.01, -0.04, "Both models were trained with the per-episode square; they differ only in the "
             "IDM loss. Probes as in analyze.py, on held-out validation episodes.",
             fontsize=11, color=TEXT_MUTED)
    fig.tight_layout()
    save(fig, Path(args.out), "takeover")
    print(f"figure -> {Path(args.out) / 'takeover.png'}")


if __name__ == "__main__":
    main()
