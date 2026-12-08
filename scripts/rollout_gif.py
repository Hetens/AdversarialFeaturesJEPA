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

# Columns after the real clip: ((name, detail), run folder, embedding level)
MODEL_SETS = {
    "lewm": [
        (("LeWM", "no square"), "baseline_s0", 1),
        (("LeWM", "episode square"), "episode_s0", 1),
        (("LeWM + IDM", "episode square"), "idm_episode_s0", 1),
    ],
    "hjepa": [
        (("H-JEPA level 1", "no square"), "hjepa_baseline_s0", 1),
        (("H-JEPA level 1", "episode square"), "hjepa_episode_s0", 1),
        (("H-JEPA + IDM L1", "episode square"), "hjepa_idm_episode_s0", 1),
        (("H-JEPA + IDM L2", "one step per 10 env steps"), "hjepa_idm_episode_s0", 2),
    ],
}
SET_TITLES = {"lewm": "LeWM", "hjepa": "H-JEPA"}

# Layout in output pixels, colors from docs/index.html and plot_style.py
TILE = 256                 # 64 px frames drawn at 4x
GAP, MARGIN, ROW_LABEL = 16, 36, 40
INK, MUTED, LINE = (25, 25, 25), (102, 102, 102), (228, 228, 228)
NAVY, ACCENT = (19, 35, 63), (244, 114, 48)
GOOD, BAD = (42, 157, 78), (192, 57, 43)
FONT_DIR = Path(__import__("matplotlib").__file__).parent / "mpl-data" / "fonts" / "ttf"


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


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """DejaVu Sans, the font of the other figures (shipped with matplotlib)."""
    return ImageFont.truetype(str(FONT_DIR / f"DejaVuSans{'-Bold' if bold else ''}.ttf"), size)


def tile(frame: np.ndarray, border: tuple) -> Image.Image:
    """A 64 px frame at 4x with rounded corners and a colored border."""
    img = Image.fromarray(frame).resize((TILE, TILE), Image.NEAREST)
    out = Image.new("RGB", (TILE, TILE), "white")
    mask = Image.new("L", (TILE, TILE), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, TILE - 1, TILE - 1), radius=12, fill=255)
    out.paste(img, (0, 0), mask)
    ImageDraw.Draw(out).rounded_rectangle((0, 0, TILE - 1, TILE - 1), radius=12, outline=border, width=5)
    return out


def to_palette(frame: Image.Image, exact: list[tuple]) -> Image.Image:
    """GIF frame whose palette holds every color in `exact` exactly; median cut fills the rest."""
    exact = list(dict.fromkeys(exact))[:200]
    rest = frame.quantize(256 - len(exact), method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * (256 - len(exact))]
    palette = [v for c in exact for v in c] + rest
    pal = np.array(palette, dtype=np.int32).reshape(-1, 3)
    # exact nearest palette entry per color (PIL's own palette mapping is approximate)
    colors, inverse = np.unique(np.asarray(frame).reshape(-1, 3), axis=0, return_inverse=True)
    nearest = ((colors[:, None, :].astype(np.int32) - pal[None]) ** 2).sum(-1).argmin(1)
    out = Image.fromarray(nearest[inverse.ravel()].reshape(frame.height, frame.width).astype(np.uint8), "P")
    out.putpalette(palette)
    return out


def render(k: int, L: int, fs: int, set_title: str, headers: list[tuple[str, str]], clips: list[int],
           episodes: np.ndarray, tiles: dict, errors: dict, notes: dict) -> Image.Image:
    """One GIF frame: header with step progress, then one row of tiles per clip, then a legend.

    tiles[(c, k)] lists frames (ground truth first); errors[(c, col)] is the error ratio per step
    of model column col (None for the real clip); notes[(c, col, k)] is an optional caption."""
    n = len(headers)
    width = 2 * MARGIN + ROW_LABEL + n * TILE + (n - 1) * GAP
    small = font(17)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, words = [""], ("Models predict embeddings, not pixels: each tile is the validation frame from another "
                          "episode whose embedding is nearest the prediction.").split()
    for w in words:  # wrap to the frame width
        if probe.textlength(f"{lines[-1]} {w}", font=small) > width - 2 * MARGIN:
            lines.append("")
        lines[-1] = f"{lines[-1]} {w}".strip()
    head, col_head, caption, row_gap, legend = 118, 66, 40, 22, 40 + 26 * (len(lines) + 1)
    height = head + col_head + len(clips) * (TILE + caption) + (len(clips) - 1) * row_gap + legend
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)

    # Title and step progress
    d.text((MARGIN, 26), f"{set_title}: predicted rollout vs. ground truth", fill=NAVY, font=font(32, True))
    status = "start frame (encoded)" if k == 0 else f"predicted step {k} of {L}: {k * fs} env steps ahead"
    d.text((MARGIN, 72), status, fill=INK, font=font(22))
    seg, sgap = 30, 6
    x0 = width - MARGIN - (L + 1) * seg - L * sgap
    for i in range(L + 1):
        x = x0 + i * (seg + sgap)
        d.rounded_rectangle((x, 80, x + seg, 92), radius=6, fill=ACCENT if i <= k else LINE)
    d.text((x0 - 12, 86), "rollout", fill=MUTED, font=font(18), anchor="rm")

    # Column headers
    x_cols = [MARGIN + ROW_LABEL + i * (TILE + GAP) for i in range(n)]
    for x, (name, detail) in zip(x_cols, headers):
        d.text((x + 2, head), name, fill=INK, font=font(22, True))
        d.text((x + 2, head + 30), detail, fill=MUTED, font=font(18))

    # Rows
    y = head + col_head
    for c, s in enumerate(clips):
        lab = Image.new("RGBA", (TILE, ROW_LABEL), (255, 255, 255, 0))
        ImageDraw.Draw(lab).text((TILE // 2, ROW_LABEL // 2), f"clip {'AB'[c] if c < 2 else c}  ·  episode "
                                 f"{int(episodes[s])}", fill=MUTED, font=font(18), anchor="mm")
        lab = lab.rotate(90, expand=True)
        im.paste(lab, (MARGIN - 6, y), lab)
        for col, (x, frame) in enumerate(zip(x_cols, tiles[(c, k)])):
            err = errors[(c, col)]
            if err is None:
                border, text, color = NAVY, f"frame t + {k * fs}", MUTED
            elif k == 0:
                border, text, color = LINE, "start: encoded", MUTED
            else:
                e = err[k]
                border = GOOD if e < 1 else BAD
                text, color = f"error {e:.2f}×", border
            im.paste(tile(frame, border), (x, y))
            d.text((x + 4, y + TILE + 8), text, fill=color, font=font(20, err is not None and k > 0))
            note = notes.get((c, col, k))
            if note:
                d.text((x + TILE - 4, y + TILE + 10), note, fill=MUTED, font=font(16), anchor="ra")
        y += TILE + caption + row_gap

    # Legend
    y = height - legend + 6
    d.line((MARGIN, y - 10, width - MARGIN, y - 10), fill=LINE, width=2)
    for line in lines:
        d.text((MARGIN, y), line, fill=MUTED, font=small)
        y += 26
    y -= 26
    d.text((MARGIN, y + 26), "error = distance to the true embedding ÷ mean distance of one real step;", fill=MUTED,
           font=small)
    x = MARGIN + d.textlength("error = distance to the true embedding ÷ mean distance of one real step; ", font=small)
    d.text((x, y + 26), "green < 1", fill=GOOD, font=font(17, True))
    x += d.textlength("green < 1 ", font=font(17, True))
    d.text((x, y + 26), "(closer than one step),", fill=MUTED, font=small)
    x += d.textlength("(closer than one step), ", font=small)
    d.text((x, y + 26), "red ≥ 1", fill=BAD, font=font(17, True))
    x += d.textlength("red ≥ 1 ", font=font(17, True))
    d.text((x, y + 26), "(lost).", fill=MUTED, font=small)
    return im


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
    panels = {(c, k): [stamp_square(obs[[s + k * fs]], episode_rgb[[s + k * fs]], size)[0]]
              for c, s in enumerate(clips) for k in range(L + 1)}
    errors = {(c, 0): None for c in range(len(clips))}   # per (clip, column): error ratio per step
    notes = {}
    bank_all = np.arange(0, len(obs), args.bank_stride)

    for col, (title, run, level) in enumerate(MODELS, start=1):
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
                if stride > 1 and k % stride:
                    notes[(c, col, k)] = "held"
            errors[(c, col)] = err.numpy()[np.arange(L + 1) // stride]
            print(f"{' '.join(title):28s} clip {c}: prediction error / mean step size by step {np.round(err.numpy(), 2)}")

    # The real clip is stamped like the episode-square models saw it (the no-square model saw it clean).
    headers = [("Ground truth", "dataset clip")] + [t for t, _, _ in MODELS]
    gif = [render(k, L, fs, SET_TITLES[args.set], headers, clips, episodes, panels, errors, notes)
           for k in range(L + 1)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "rollout_retrieval" if args.set == "lewm" else f"rollout_retrieval_{args.set}"
    # Exact colors for the UI and the stamped squares, the rest of each frame's palette from the frame.
    square_rgb = {tuple(int(v) for v in episode_rgb[i]) for c, s in enumerate(clips) for i in range(s, s + L * fs + 1)}
    square_rgb |= {tuple(int(v) for v in t[0, 0]) for tiles in panels.values() for t in tiles}
    gif = [to_palette(f, [(255, 255, 255), INK, MUTED, LINE, NAVY, ACCENT, GOOD, BAD, *sorted(square_rgb)])
           for f in gif]
    gif[0].save(out / f"{name}.gif", save_all=True, append_images=gif[1:], optimize=True, loop=0,
                duration=[1600] + [900] * (L - 1) + [3000])  # hold the start and the last step
    gif[-1].convert("RGB").save(out / f"{name}_last.png")
    print(f"-> {out / name}.gif")


if __name__ == "__main__":
    main()
