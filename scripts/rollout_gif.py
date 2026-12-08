"""GIF: what each world model predicts over a few steps, next to what actually happened.

    python scripts/rollout_gif.py --runs-dir runs/unity --out docs/figures               # LeWM models
    python scripts/rollout_gif.py --set hjepa --runs-dir runs/unity --out docs/figures   # H-JEPA models

The models predict embeddings, not pixels (there is no decoder). To show a prediction,
we retrieve the validation frame whose embedding is nearest to it:

  1. Take a real validation clip: a start frame and the next ``--steps`` action blocks
     (5 env steps each).
  2. For each model, encode the start frame and roll the predictor forward under the
     clip's true actions, giving predicted embeddings z_hat_1 .. z_hat_L.
  3. Encode a bank of validation frames from *other* episodes (so the true frame is never
     in the bank) and show, for every step, the bank frame nearest to z_hat_k.

Every frame carries a square stamped the way that model saw it in training (one color per
episode, none for the no-square model). The left column is the real clip. A good world
model retrieves a frame with the arm and cube where the real ones are; a model whose
embedding encodes only the square retrieves a frame with a similar square color instead.

H-JEPA level 2 predicts in its own space E2(z), one step per ``stride2`` level-1 steps
(10 env steps), driven by macro-actions pooled from the true actions; its bank is encoded
with E2 too, and its column only changes on the level-2 steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from DataLoading.clip_dataset import episode_ids, preprocess_frames, square_colors, stamp_square  # noqa: E402
from lewm.hjepa import build_model  # noqa: E402
from scripts.analyze import CUBE_XYZ  # noqa: E402
from scripts.train import load_split, pick_device  # noqa: E402

# Columns after the real clip: (title, run folder, embedding level)
MODEL_SETS = {
    "lewm": [
        ("LeWM, no square", "baseline_s0", 1),
        ("LeWM, episode square", "episode_s0", 1),
        ("LeWM + IDM, episode square", "idm_episode_s0", 1),
    ],
    "hjepa": [
        ("H-JEPA L1, no square", "hjepa_baseline_s0", 1),
        ("H-JEPA L1, episode square", "hjepa_episode_s0", 1),
        ("H-JEPA+IDM L1, episode sq.", "hjepa_idm_episode_s0", 1),
        ("H-JEPA+IDM L2, episode sq.", "hjepa_idm_episode_s0", 2),
    ],
}
SCALE = 4  # 64 px frames drawn at 256 px


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=sorted(MODEL_SETS), default="lewm", help="which models to show")
    p.add_argument("--runs-dir", default="runs/unity")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--checkpoint-name", default="epoch_009.pt")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "Data" / "ogbench"))
    p.add_argument("--steps", type=int, default=8, help="predicted action blocks (5 env steps each)")
    p.add_argument("--clips", type=int, default=2, help="clips stacked vertically")
    p.add_argument("--bank-stride", type=int, default=2, help="use every n-th validation frame in the bank")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def pick_clips(qpos: np.ndarray, episodes: np.ndarray, span: int, n: int, rng) -> list[int]:
    """Start indices of n clips (from different episodes) where the cube really moves."""
    starts = np.arange(len(episodes) - span)
    starts = starts[episodes[starts] == episodes[starts + span]]
    cube_move = np.linalg.norm(qpos[starts + span, CUBE_XYZ] - qpos[starts, CUBE_XYZ], axis=1)
    moving = starts[cube_move > 0.08]                        # cube carried > 8 cm over the clip
    chosen, used = [], set()
    for s in rng.permutation(moving):
        if episodes[s] not in used:
            chosen.append(int(s)), used.add(episodes[s])
        if len(chosen) == n:
            break
    return chosen


def label(img: Image.Image, text: str, font) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + 34), "white")
    out.paste(img, (0, 34))
    ImageDraw.Draw(out).text((6, 8), text, fill=(25, 25, 25), font=font)
    return out


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    runs = Path(args.runs_dir)
    MODELS = MODEL_SETS[args.set]
    cfg0 = json.loads((runs / MODELS[0][1] / "config.json").read_text())
    dataset, size, fs = cfg0["train"]["dataset"], cfg0["train"]["square_size"], cfg0["model"]["frameskip"]

    data = load_split(dataset, Path(args.data_dir), "val")
    obs, episodes = data["observations"], episode_ids(data)
    qpos = np.load(Path(args.data_dir) / f"{dataset}-val.npz")["qpos"]
    L = args.steps
    clips = pick_clips(qpos, episodes, L * fs, args.clips, rng)
    episode_rgb = square_colors(data, "episode", seed=1)              # (N, 3): one color per episode
    print(f"clips start at {clips} (episodes {[int(episodes[c]) for c in clips]})")

    # (clip, step) -> list of panels; the real clip first
    panels = {(c, k): [obs[s + k * fs]] for c, s in enumerate(clips) for k in range(L + 1)}
    bank_all = np.arange(0, len(obs), args.bank_stride)

    for title, run, level in MODELS:
        ckpt = torch.load(runs / run / args.checkpoint_name, map_location="cpu", weights_only=False)
        cfg, run_cfg = ckpt["config"]["model"], ckpt["config"]
        model = build_model(cfg)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        lewm = model.level1 if cfg.get("model") == "hjepa" else model
        stride = model.stride2 if level == 2 else 1  # level-1 steps per prediction
        with_square = run_cfg["train"]["square_mode"] != "baseline"

        def stamp(frames: np.ndarray, idx: np.ndarray) -> np.ndarray:
            frames = np.array(frames)
            return stamp_square(frames, episode_rgb[idx], size) if with_square else frames

        @torch.no_grad()
        def encode(frames: np.ndarray) -> torch.Tensor:  # (n, H, W, 3) -> (n, D)
            out = []
            for i in range(0, len(frames), 512):
                z = lewm.encode(preprocess_frames(frames[i : i + 512], cfg["img_size"])[:, None].to(device))
                out.append((model.encode2(z) if level == 2 else z)[:, 0].float().cpu())
            return torch.cat(out)

        @torch.no_grad()
        def rollout(z0: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:  # (1, D), (1, L, fs*A) -> (L/stride+1, D)
            if level == 1:
                return lewm.rollout(z0[:, None].to(device), acts)[0].float().cpu()
            a1 = lewm.encode_actions(acts)                                    # (1, L, D)
            macros = model.macro_encoder(a1.view(1, L // stride, stride, -1))  # pooled per level-2 step
            return model.rollout2(z0[:, None].to(device), macros)[0].float().cpu()

        mean = np.tile(run_cfg["action_mean"], fs)
        std = np.tile(run_cfg["action_std"], fs)
        for c, s in enumerate(clips):
            bank = bank_all[episodes[bank_all] != episodes[s]]           # other episodes only
            bank_z = encode(stamp(obs[bank], bank))                      # (B, D)
            z0 = encode(stamp(obs[[s]], np.array([s])))                  # (1, D)
            raw = data["actions"][s : s + L * fs].reshape(1, L, -1)
            acts = torch.from_numpy(((raw - mean) / std).astype(np.float32)).to(device)
            pred = rollout(z0, acts)                                     # (L/stride + 1, D)
            when = s + fs * stride * np.arange(len(pred))                # env index of each prediction
            true = encode(stamp(obs[when], when))
            nearest = torch.cdist(pred, bank_z).argmin(1).numpy()
            err = (pred - true).norm(dim=1) / (true[1:] - true[:-1]).norm(dim=1).mean()
            for k in range(L + 1):  # a level-2 column holds its last prediction between level-2 steps
                j = bank[nearest[k // stride]]
                panels[(c, k)].append(stamp(obs[[j]], np.array([j]))[0])
            print(f"{title:28s} clip {c}: prediction error / mean step size by step {np.round(err.numpy(), 2)}")

    # Stamp the real clip like the episode-square models saw it (the no-square model saw it clean).
    font = ImageFont.load_default(size=17) if hasattr(ImageFont, "load_default") else None
    titles = ["Real (dataset)"] + [t for t, _, _ in MODELS]
    gif = []
    for k in range(L + 1):
        rows = []
        for c, s in enumerate(clips):
            real = stamp_square(np.array(panels[(c, k)][0])[None], episode_rgb[[s + k * fs]], size)[0]
            tiles = [real] + panels[(c, k)][1:]
            imgs = [Image.fromarray(t).resize((64 * SCALE, 64 * SCALE), Image.NEAREST) for t in tiles]
            if c == 0:
                imgs = [label(im, t, font) for im, t in zip(imgs, titles)]
            row = Image.new("RGB", (sum(im.width for im in imgs) + 12 * (len(imgs) - 1), imgs[0].height), "white")
            x = 0
            for im in imgs:
                row.paste(im, (x, 0))
                x += im.width + 12
            rows.append(row)
        header = 40
        frame = Image.new("RGB", (rows[0].width + 24, header + sum(r.height for r in rows) + 12 * len(rows)), "white")
        step_text = "start frame (encoded)" if k == 0 else f"predicted step {k}  ({k * fs} env steps ahead, true actions)"
        ImageDraw.Draw(frame).text((12, 10), step_text, fill=(25, 25, 25), font=font)
        y = header
        for r in rows:
            frame.paste(r, (12, y))
            y += r.height + 12
        gif.append(frame)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "rollout_retrieval" if args.set == "lewm" else f"rollout_retrieval_{args.set}"
    gif[0].save(out / f"{name}.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * 2,
                duration=700, loop=0)
    gif[-1].save(out / f"{name}_last.png")
    print(f"-> {out / name}.gif")


if __name__ == "__main__":
    main()
