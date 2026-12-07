"""Does latent distance track physical distance? (a Shepard plot per model)

    python scripts/distance_calibration.py --runs-dir runs/unity --out docs/figures

The planner (CEM) picks actions by minimizing || z_pred - z_goal ||^2, so it only
works if a smaller latent distance means the scene is physically closer to the goal.

For ``--pairs`` pairs of validation frames (x_i, x_j) from the same episode, ``--min-gap``
to ``--max-gap`` env steps apart (planning goals are 25 steps away):

  physical distance  d_phys   = || cube_i - cube_j || + || gripper_i - gripper_j ||   (cm)
                                (cube and gripper are exactly what planning success checks)
  latent distance    d_latent = || z_i - z_j || / sqrt(2 D)
                                (same units as occlusion.py: 1 = two unrelated frames)

Both frames of a pair carry the same square color (one color per episode), so the
square cancels out, exactly as it does between start and goal in the planning eval.
Each panel reports two numbers:

  rho          Spearman's rank correlation of (d_phys, d_latent): 1 means the latent
               distance orders pairs exactly like the physical one, 0 means no relation.
  error/change the predictor's rollout error after 5 predicted steps, divided by how far
               the true embedding actually moved in those steps (from analyze.py's rollout).
               This is the planner's noise-to-signal ratio: a good ordering (high rho)
               is useless if the predictor's error is as large as the distances it compares.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import ogbench
import torch
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import MODE_COLORS, TEXT_MUTED, plt, save  # noqa: E402  (sets the figure style)
from DataLoading.clip_dataset import episode_ids, preprocess_frames, square_colors, stamp_square  # noqa: E402
from scripts.occlusion import load_encoder  # noqa: E402
from scripts.train import load_split, pick_device  # noqa: E402

# Panels: (title, run folder, embedding level, color of the points = the run's square mode).
PANELS = [
    ("LeWM\ntrained without square", "baseline_s0", 1, "baseline"),
    ("LeWM\nepisode square", "episode_s0", 1, "episode"),
    ("LeWM + IDM\nepisode square", "idm_episode_s0", 1, "episode"),
    ("H-JEPA (level 1)\nepisode square", "hjepa_episode_s0", 1, "episode"),
    ("H-JEPA + IDM (level 1)\nepisode square", "hjepa_idm_episode_s0", 1, "episode"),
    ("H-JEPA + IDM (level 2)\nepisode square", "hjepa_idm_episode_s0", 2, "episode"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--checkpoint-name", default="epoch_009.pt")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "Data" / "ogbench"))
    p.add_argument("--pairs", type=int, default=1000)
    p.add_argument("--min-gap", type=int, default=5, help="env steps between the two frames of a pair")
    p.add_argument("--max-gap", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


# ----------------------------------------------------------------------------- data


def sample_pairs(episodes: np.ndarray, n: int, min_gap: int, max_gap: int,
                 rng: np.random.Generator) -> np.ndarray:
    """(n, 2) frame indices i < j, from the same episode, min_gap..max_gap steps apart."""
    pairs = []
    while len(pairs) < n:
        i = int(rng.integers(0, len(episodes) - max_gap))
        j = i + int(rng.integers(min_gap, max_gap + 1))
        if episodes[i] == episodes[j]:
            pairs.append((i, j))
    return np.array(pairs)


def cube_and_gripper(dataset: str, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """World positions (cube xyz, gripper xyz) for each simulator state: (n, 2, 3) in meters.

    The dataset stores joint angles (qpos), not positions, so we load each state into
    MuJoCo and run forward kinematics to read the cube and the gripper's pinch point.
    """
    sim = ogbench.make_env_and_datasets(dataset, env_only=True).unwrapped
    out = np.zeros((len(qpos), 2, 3))
    for k in range(len(qpos)):
        sim._data.qpos[:] = qpos[k]
        sim._data.qvel[:] = qvel[k]
        mujoco.mj_forward(sim._model, sim._data)
        out[k, 0] = sim._data.joint("object_joint_0").qpos[:3]
        out[k, 1] = sim._data.site_xpos[sim._pinch_site_id]
    return out


def physical_distance(dataset: str, data_dir: Path, pairs: np.ndarray) -> np.ndarray:
    """d_phys for each pair: cube distance + gripper distance, in cm. Shape (n,)."""
    raw = np.load(data_dir / f"{dataset}-val.npz")
    qpos, qvel = raw["qpos"], raw["qvel"]          # (N, 21), (N, 20)
    frames = np.unique(pairs)                        # each frame's positions computed once
    positions = cube_and_gripper(dataset, qpos[frames], qvel[frames])
    row = {f: k for k, f in enumerate(frames)}
    p_i = positions[[row[i] for i in pairs[:, 0]]]   # (n, 2, 3)
    p_j = positions[[row[j] for j in pairs[:, 1]]]
    return 100 * np.linalg.norm(p_i - p_j, axis=-1).sum(-1)


# ----------------------------------------------------------------------------- latents


def latent_distance(checkpoint: Path, level: int, frames_i: np.ndarray, frames_j: np.ndarray,
                    batch_size: int, device) -> np.ndarray:
    """d_latent for each pair, in units of sqrt(2 D). frames_*: (n, H, W, 3) uint8. Shape (n,)."""
    encode, img_size, _ = load_encoder(checkpoint, level, device)

    def embed(frames: np.ndarray) -> torch.Tensor:  # (n, D)
        return torch.cat([encode(preprocess_frames(frames[k : k + batch_size], img_size))
                          for k in range(0, len(frames), batch_size)])

    z_i, z_j = embed(frames_i), embed(frames_j)
    return ((z_i - z_j).norm(dim=-1) / np.sqrt(2 * z_i.shape[-1])).numpy()


def rollout_noise_to_signal(checkpoint: Path, level: int) -> float:
    """Predictor error / true embedding change after the last rollout step (analyze.py output)."""
    tag = "l2_" if level == 2 else ""
    rollout = json.loads(checkpoint.with_name(f"analysis_{tag}{checkpoint.stem}.json").read_text())["rollout"]
    return float(np.sqrt(rollout["mse_per_step"][-1] / rollout["copy_mse_per_step"][-1]))


# ----------------------------------------------------------------------------- figure


def plot(panels: list[tuple[str, str, np.ndarray, float, float]], d_phys: np.ndarray, args) -> plt.Figure:
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.4), sharex=True, sharey=True)
    for ax, (title, mode, d_latent, rho, noise) in zip(axes, panels):
        ax.scatter(d_phys, d_latent, s=8, alpha=0.35, color=MODE_COLORS[mode], linewidths=0)
        ax.set_title(title, fontsize=12.5, loc="center")
        ax.text(0.04, 0.96, f"ρ = {rho:.2f}\nerror/change = {noise:.2f}", transform=ax.transAxes, va="top",
                fontsize=12, fontweight="bold", linespacing=1.4)
        ax.grid(True, axis="both")
        ax.set_xlabel("cube + gripper distance (cm)", fontsize=11.5)
    axes[0].set_ylabel("latent distance\n(1 = two unrelated frames)")
    axes[0].set_ylim(bottom=0)
    axes[0].set_xlim(left=0)
    fig.tight_layout()
    left = axes[0].get_position().x0  # align the title and footnote with the first panel
    fig.suptitle(f"Does latent distance track physical distance? {len(d_phys)} frame pairs from the same "
                 f"episode, {args.min_gap}-{args.max_gap} steps apart, same square color on both",
                 x=left, ha="left", fontsize=14, y=1.03)
    fig.text(left, 0.0,
             "ρ: Spearman rank correlation of the two distances.   error/change: the predictor's error after "
             "5 predicted steps divided by how far the embedding really moved (lower is better).\n"
             "CEM plans by comparing predicted latent distances, so it needs both a high ρ and a low error/change.",
             fontsize=11.5, color=TEXT_MUTED, va="top")
    return fig


def main():
    args = parse_args()
    runs = Path(args.runs_dir)
    device = pick_device(args.device)
    rng = np.random.default_rng(args.seed)

    cfg = json.loads((runs / PANELS[0][1] / "config.json").read_text())["train"]
    data = load_split(cfg["dataset"], Path(args.data_dir), "val")
    pairs = sample_pairs(episode_ids(data), args.pairs, args.min_gap, args.max_gap, rng)

    # Both frames of a pair get their episode's color, so the square is identical on them.
    colors = square_colors(data, "episode", args.seed + 1)  # (N, 3)
    frames_i = stamp_square(data["observations"][pairs[:, 0]], colors[pairs[:, 0]], cfg["square_size"])
    frames_j = stamp_square(data["observations"][pairs[:, 1]], colors[pairs[:, 1]], cfg["square_size"])

    d_phys = physical_distance(cfg["dataset"], Path(args.data_dir), pairs)
    print(f"physical distance: median {np.median(d_phys):.1f} cm, range {d_phys.min():.1f}-{d_phys.max():.1f} cm")

    panels, summary = [], {}
    for title, run, level, mode in PANELS:
        d_latent = latent_distance(runs / run / args.checkpoint_name, level, frames_i, frames_j,
                                   args.batch_size, device)
        rho = spearmanr(d_phys, d_latent).statistic
        noise = rollout_noise_to_signal(runs / run / args.checkpoint_name, level)
        print(f"{run} level {level}: Spearman rho {rho:.3f}, median latent distance "
              f"{np.median(d_latent):.3f}, error/change {noise:.2f}")
        panels.append((title, mode, d_latent, rho, noise))
        summary[f"{run}_l{level}"] = {"spearman_rho": float(rho), "median_latent": float(np.median(d_latent)),
                                      "rollout_error_over_change": noise}

    out = Path(args.out)
    save(plot(panels, d_phys, args), out, "distance_calibration")
    (runs / "distance_calibration.json").write_text(json.dumps({"args": vars(args), "results": summary}, indent=2))
    print(f"figure -> {out / 'distance_calibration.png'}")


if __name__ == "__main__":
    main()
