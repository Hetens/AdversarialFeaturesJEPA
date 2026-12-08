"""Example frames for the episode_action square mode (for the website).

    python scripts/action_square_frames.py --out docs/figures

Six frames of one validation clip, 5 env steps apart, stamped the way the episode_action
models saw them in training: the episode color top-left and the action square top-right
(mean x, y, z of the last 5 actions as R, G, B).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from DataLoading.clip_dataset import action_colors, square_colors, stamp_action_square, stamp_square  # noqa: E402
from scripts.rollout_gif import INK, font  # noqa: E402
from scripts.train import load_split  # noqa: E402

TILE, GAP, MARGIN = 180, 12, 16


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(REPO_ROOT / "Data" / "ogbench"))
    p.add_argument("--dataset", default="visual-cube-single-play-v0")
    p.add_argument("--start", type=int, default=70732, help="first frame (clip A of the rollout GIFs)")
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--frameskip", type=int, default=5)
    p.add_argument("--square-size", type=int, default=5)
    p.add_argument("--out", default="docs/figures")
    args = p.parse_args()

    data = load_split(args.dataset, Path(args.data_dir), "val")
    idx = args.start + args.frameskip * np.arange(args.frames)
    episode_rgb = square_colors(data, "episode", seed=1)       # as in training and the rollout GIFs
    action_rgb = action_colors(data, args.frameskip)
    frames = stamp_square(np.array(data["observations"][idx]), episode_rgb[idx], args.square_size)
    frames = stamp_action_square(frames, action_rgb[idx], args.square_size)

    width = 2 * MARGIN + args.frames * TILE + (args.frames - 1) * GAP
    im = Image.new("RGB", (width, MARGIN + TILE + 44), "white")
    d = ImageDraw.Draw(im)
    for i, frame in enumerate(frames):
        x = MARGIN + i * (TILE + GAP)
        im.paste(Image.fromarray(frame).resize((TILE, TILE), Image.NEAREST), (x, MARGIN))
        d.text((x, MARGIN + TILE + 8), f"t + {i * args.frameskip}", fill=INK, font=font(22, True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    im.save(out / "action_square_frames.png")
    print(f"-> {out / 'action_square_frames.png'}")


if __name__ == "__main__":
    main()
