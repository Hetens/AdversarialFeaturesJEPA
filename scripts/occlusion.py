"""Occlusion maps: which pixels does a trained encoder's embedding depend on?

    python scripts/occlusion.py --runs-dir runs/unity --out docs/figures

Method, for one frame x (64 x 64 RGB) and an encoder E that maps it to z = E(x) in R^D:

  1. Slide a ``window`` x ``window`` patch over the frame, ``stride`` pixels at a time.
  2. For each position, paint the patch with the mean pixel color of the sampled
     frames, giving an occluded frame x_occ, and measure how far the embedding
     moves: shift = || E(x_occ) - E(x) ||_2.
  3. Each pixel's score is the mean shift over all windows that cover it.

A high score means that covering that pixel moves the embedding a lot, so the
embedding depends on it. Scores are averaged over ``--frames`` validation frames.

Units: every model here is trained with SIGReg, which pushes each embedding
dimension toward unit variance. Two independent embeddings are then about
sqrt(2 D) apart (19.6 for D = 192). Dividing by sqrt(2 D) puts every model on the
same scale, so a score of 0.5 means "covering this pixel moves the embedding
half as far as switching to an unrelated frame".

Every model sees the same frames, each with a 5 x 5 square of a random color in
the top-left corner, as in the "with square" probes of analyze.py.

Results are cached next to each checkpoint as occlusion_<level tag><stem>.npz,
and only missing ones are computed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import TEXT_MUTED, plt, save  # noqa: E402  (sets the figure style)
from DataLoading.clip_dataset import preprocess_frames, stamp_square  # noqa: E402
from lewm.hjepa import build_model  # noqa: E402
from scripts.train import load_split, pick_device  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Columns of the figure: (title, run folder, embedding level).
PANELS = [
    ("LeWM\ntrained without square", "baseline_s0", 1),
    ("LeWM\nepisode square", "episode_s0", 1),
    ("LeWM\nframe square", "frame_s0", 1),
    ("LeWM + IDM\nepisode square", "idm_episode_s0", 1),
    ("H-JEPA (level 1)\nepisode square", "hjepa_episode_s0", 1),
    ("H-JEPA + IDM (level 1)\nepisode square", "hjepa_idm_episode_s0", 1),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--checkpoint-name", default="epoch_009.pt")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "Data" / "ogbench"))
    p.add_argument("--frames", type=int, default=48, help="validation frames averaged per model")
    p.add_argument("--window", type=int, default=8, help="occluder side in pixels (= one ViT patch)")
    p.add_argument("--stride", type=int, default=2, help="occluder step in pixels")
    p.add_argument("--example", type=int, default=0, help="which sampled frame to show in the top row")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true", help="recompute cached maps")
    return p.parse_args()


# ----------------------------------------------------------------------------- model


def load_encoder(checkpoint: Path, level: int, device: torch.device):
    """Return (encode, img_size, dataset name). ``encode`` maps (B, 3, H, W) -> (B, D)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]["model"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    is_hjepa = cfg.get("model") == "hjepa"
    lewm = model.level1 if is_hjepa else model  # the level-1 JEPA that owns the pixel encoder
    if level == 2 and not is_hjepa:
        raise ValueError(f"{checkpoint}: level 2 needs an H-JEPA checkpoint")

    @torch.no_grad()
    def encode(pixels: torch.Tensor) -> torch.Tensor:
        z = lewm.encode(pixels[:, None].to(device))  # (B, 1, D): the encoder expects a time axis
        if level == 2:
            z = model.encode2(z)
        return z[:, 0].float().cpu()                   # (B, D)

    return encode, cfg["img_size"], ckpt["config"]["train"]["dataset"]


# ----------------------------------------------------------------------------- occlusion


def window_corners(size: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Top-left (row, col) of every occluder position on a size x size frame."""
    starts = list(range(0, size - window + 1, stride))
    return [(r, c) for r in starts for c in starts]


def occlusion_map(encode, frame: np.ndarray, fill: np.ndarray, img_size: int,
                  window: int, stride: int, batch_size: int) -> np.ndarray:
    """Per-pixel embedding shift for one frame.

    frame: (H, W, 3) uint8.  fill: (3,) uint8 occluder color.  Returns (H, W) float.
    """
    H, W, _ = frame.shape
    corners = window_corners(H, window, stride)

    # Stack the clean frame and one occluded copy per window position: (1 + P, H, W, 3).
    frames = np.repeat(frame[None], 1 + len(corners), axis=0)
    for i, (r, c) in enumerate(corners, start=1):
        frames[i, r : r + window, c : c + window] = fill

    pixels = preprocess_frames(frames, img_size)  # (1 + P, 3, S, S), normalized
    z = torch.cat([encode(pixels[i : i + batch_size]) for i in range(0, len(pixels), batch_size)])
    shift = (z[1:] - z[0]).norm(dim=-1).numpy()  # (P,): how far each occlusion moved z

    # Spread each window's shift over the pixels it covered, then average per pixel.
    total, count = np.zeros((H, W)), np.zeros((H, W))
    for s, (r, c) in zip(shift, corners):
        total[r : r + window, c : c + window] += s
        count[r : r + window, c : c + window] += 1
    return total / count


def sample_frames(data_dir: Path, dataset: str, n: int, square_size: int, seed: int) -> np.ndarray:
    """``n`` random validation frames, each with a random-color corner square: (n, H, W, 3) uint8."""
    rng = np.random.default_rng(seed)
    obs = load_split(dataset, data_dir, "val")["observations"]        # (N, H, W, 3), memory-mapped
    frames = obs[np.sort(rng.choice(len(obs), n, replace=False))]     # fancy indexing copies into RAM
    colors = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    return stamp_square(frames, colors, square_size)


def compute_or_load(checkpoint: Path, level: int, frames: np.ndarray, args, device) -> dict:
    """Mean and example occlusion maps for one checkpoint, cached in an .npz beside it."""
    tag = "l2_" if level == 2 else ""
    cache = checkpoint.with_name(f"occlusion_{tag}{checkpoint.stem}.npz")
    settings = dict(frames=len(frames), window=args.window, stride=args.stride, seed=args.seed)
    if cache.exists() and not args.force:
        saved = np.load(cache)
        if json.loads(str(saved["settings"])) == settings:
            return dict(saved)

    encode, img_size, _ = load_encoder(checkpoint, level, device)
    fill = frames.reshape(-1, 3).mean(0).astype(np.uint8)  # mean pixel color of the sample
    maps = np.stack([
        occlusion_map(encode, f, fill, img_size, args.window, args.stride, args.batch_size)
        for f in frames
    ])                                                       # (n, H, W)
    dim = encode(preprocess_frames(frames[:1], img_size)).shape[-1]
    maps = maps / np.sqrt(2 * dim)                          # units of "a random-frame distance"

    result = dict(mean_map=maps.mean(0), maps=maps, settings=json.dumps(settings))
    np.savez_compressed(cache, **result)
    print(f"  cached -> {cache}")
    return result


def square_share(heat: np.ndarray, square_size: int) -> float:
    """Fraction of a map's total score that sits on the corner square's pixels."""
    return float(heat[:square_size, :square_size].sum() / heat.sum())


# ----------------------------------------------------------------------------- figure


# Viridis: perceptually uniform, readable in grayscale and by colorblind viewers,
# and dark (not white) at zero, so weak but real structure still shows up.
HEAT = plt.get_cmap("viridis")
BOX = "white"  # outline of the corner square; stands out against every viridis color


def overlay_cmap() -> LinearSegmentedColormap:
    """The heat ramp with transparency rising from 0 to 0.9, to lay over a photo."""
    colors = HEAT(np.linspace(0, 1, 256))
    colors[:, 3] = np.linspace(0, 0.9, 256)
    return LinearSegmentedColormap.from_list("heat_overlay", colors)


def plot(panels: list[tuple[str, dict]], frames: np.ndarray, args, square_size: int) -> plt.Figure:
    """Top row: one example frame with its map overlaid. Bottom row: the mean map.

    Both rows share one color scale across all models, so colors are comparable.
    The scale is square-root (PowerNorm, gamma 0.5): the square's peak near 1.0 would
    otherwise wash out the 0.1-0.3 scores on the arm and cube. The colorbar keeps
    the true values.
    """
    vmax = max(r["maps"][args.example].max() for _, r in panels)
    vmax = max(vmax, max(r["mean_map"].max() for _, r in panels))
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n + 1.2, 6.9), squeeze=False,
                             gridspec_kw=dict(hspace=0.12, wspace=0.06))
    overlay = overlay_cmap()

    for col, (title, result) in enumerate(panels):
        top, bottom = axes[0, col], axes[1, col]
        # Show the scene in dark gray so the bright end of viridis stands out on it.
        gray = frames[args.example].mean(-1) / 255  # (H, W) in [0, 1]
        top.imshow(0.1 + 0.6 * gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        top.imshow(result["maps"][args.example], cmap=overlay, norm=norm, interpolation="nearest")
        image = bottom.imshow(result["mean_map"], cmap=HEAT, norm=norm, interpolation="nearest")

        # Outline the square's pixels in both rows.
        for ax in (top, bottom):
            ax.add_patch(Rectangle((-0.5, -0.5), square_size, square_size, fill=False,
                                   edgecolor=BOX, linewidth=1.5, linestyle="--"))
        share = square_share(result["mean_map"], square_size)
        bottom.set_xlabel(f"{share:.0%} of score on the square", fontsize=12, color=TEXT_MUTED)
        top.set_title(title, fontsize=13, loc="center")
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)

    axes[0, 0].set_ylabel("one frame", fontsize=13)
    axes[1, 0].set_ylabel(f"mean of {len(frames)} frames", fontsize=13)
    bar = fig.colorbar(image, ax=axes, fraction=0.012, pad=0.015)
    bar.set_label("embedding shift when occluded\n(1 = distance between two unrelated frames)", fontsize=12)
    bar.outline.set_visible(False)
    area = square_size**2 / frames[0].shape[0] / frames[0].shape[1]
    fig.suptitle(f"Which pixels the embedding depends on ({args.window}px occluder, step {args.stride}px). "
                 f"The dashed box is the {square_size}x{square_size} square: {area:.1%} of the pixels.",
                 x=axes[0, 0].get_position().x0, ha="left", fontsize=14, y=1.0)  # align with first panel
    return fig


def main():
    args = parse_args()
    runs = Path(args.runs_dir)
    device = pick_device(args.device)

    first_cfg = json.loads((runs / PANELS[0][1] / "config.json").read_text())["train"]
    square_size = first_cfg["square_size"]
    frames = sample_frames(Path(args.data_dir), first_cfg["dataset"], args.frames, square_size, args.seed)

    panels = []
    for title, run, level in PANELS:
        checkpoint = runs / run / args.checkpoint_name
        print(f"{run} (level {level})")
        result = compute_or_load(checkpoint, level, frames, args, device)
        print(f"  {square_share(result['mean_map'], square_size):.1%} of the mean map is on the square")
        panels.append((title, result))

    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    save(plot(panels, frames, args, square_size), Path(args.out), "occlusion")
    print(f"figure -> {Path(args.out) / 'occlusion.png'}")


if __name__ == "__main__":
    main()
