"""Inside the encoder and the predictor: where the square gets in, and whether actions matter.

    python scripts/mechanisms.py --checkpoint runs/unity/episode_s0/epoch_009.pt

Writes mech_<checkpoint stem>.json next to the checkpoint. Level 1 only (LeWM, or
H-JEPA's level 1). analyze.py says *what* the final embedding keeps; this script asks
*where in the network* that is decided. Three measurements:

  layers     The ViT keeps 65 tokens per frame (a CLS token + 64 patch tokens, one per
             8 x 8 px patch) and 12 blocks update them. The embedding is read from the
             CLS token after the last block. After every block l (l = 0 is the input
             to block 1) we fit ridge probes, split train / val / test by episode, for

               cube xyz     from CLS_l and from the patch tokens P_l
               square RGB   from CLS_l (and the action square's RGB, for episode_action)

             P_l (64 tokens x 192 dims) is randomly projected to --proj-dim dims first; a
             random projection keeps linear information approximately. If the final
             embedding has lost the cube, this separates two stories: the encoder never
             computed the cube (patch probe low too), or computed it in the patch tokens
             and stopped routing it into CLS (patch probe high, CLS probe low).

  attention  In every block, the attention weight from the CLS query to the patch that
             holds the square (top-left; also top-right for episode_action), as the mean
             over heads and the max over heads, averaged over frames. Uniform attention
             is 1 / 65 = 0.015.

  actions    Does the predictor use its action input? From M start frames (stamped in the
             model's own square mode), roll the predictor out L blocks under the true
             actions and under K action sequences taken from other clips.

               action_share        variance of the final prediction across the K action
                                   sequences, as a share of its variance across starts and
                                   sequences. 0 = the actions change nothing. (Squares that
                                   differ between starts inflate the denominator.)
               shuffled_over_true  squared error to the encoded true frame with another
                                   clip's actions, divided by the error with the true
                                   actions. 1 = the predictor ignores the actions.
               action_over_motion  the same action-driven spread divided by how far the
                                   true embedding moved over those L blocks. Both come
                                   from one start frame, so the square color cancels.

Frames for "layers" and "attention" carry a random top-left square color, as in
analyze.py's "with square" probes, so every model is measured on the same inputs.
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

from DataLoading.clip_dataset import (  # noqa: E402
    action_colors, episode_ids, preprocess_frames, square_colors, stamp_action_square, stamp_square,
)
from lewm.hjepa import build_model  # noqa: E402
from scripts.analyze import CUBE_XYZ  # noqa: E402
from scripts.train import load_split, pick_device  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default=str(REPO_ROOT / "Data" / "ogbench"))
    p.add_argument("--probe-frames", type=int, default=4000)
    p.add_argument("--proj-dim", type=int, default=512, help="random projection size for the patch tokens")
    p.add_argument("--starts", type=int, default=512, help="start frames for the action measurements")
    p.add_argument("--sequences", type=int, default=16, help="alternative action sequences per start")
    p.add_argument("--rollout-steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true", help="overwrite an existing mech_*.json")
    return p.parse_args()


# ----------------------------------------------------------------------------- probes


def ridge_r2(x: torch.Tensor, y: torch.Tensor, split: np.ndarray, lams=(1.0, 10.0, 100.0, 1000.0)) -> float:
    """Held-out R^2 (mean over target columns) of a ridge probe from x (N, F) to y (N, T).

    split: (N,) with 0 = train, 1 = val (picks the ridge strength), 2 = test (reported).
    """
    x, y = x.double(), y.double()
    tr, va, te = (torch.from_numpy(split == s) for s in (0, 1, 2))
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    x = torch.cat([(x - mu) / sd, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
    gram, xty = x[tr].T @ x[tr], x[tr].T @ y[tr]
    eye = torch.eye(x.shape[1], dtype=x.dtype)

    def r2(w: torch.Tensor, rows: torch.Tensor) -> float:
        resid = (y[rows] - x[rows] @ w).pow(2).sum(0)
        total = (y[rows] - y[rows].mean(0)).pow(2).sum(0)
        return float((1 - resid / total).mean())

    weights = [torch.linalg.solve(gram + lam * eye, xty) for lam in lams]
    best = max(weights, key=lambda w: r2(w, va))
    return r2(best, te)


@torch.no_grad()
def trace_vit(vit, pixels: torch.Tensor, proj: torch.Tensor, square_tokens: list[int]):
    """Run the ViT block by block on (B, 3, H, W) and record, after every block:

    cls      (L+1, B, D)      the CLS token
    patches  (L+1, B, P)      the 64 patch tokens, flattened and projected to P dims
    attn     (L, B, heads, S) CLS-query attention weights to each token in square_tokens
    """
    x = vit.patch_embed(pixels)                                     # (B, N, D)
    x = torch.cat([vit.cls_token.expand(len(x), -1, -1), x], dim=1) + vit.pos_embed  # (B, N+1, D)
    cls, patches, attn = [x[:, 0]], [x[:, 1:].flatten(1) @ proj], []
    for block in vit.blocks:
        a = block.attention
        h = block.norm1(x)
        q = a.split_heads(a.to_q(h))[:, :, :1]                      # (B, heads, 1, dh): CLS query
        k = a.split_heads(a.to_k(h))                                # (B, heads, N+1, dh)
        w = ((q @ k.transpose(-2, -1)) / a.dim_head ** 0.5).softmax(-1)[:, :, 0]  # (B, heads, N+1)
        attn.append(w[:, :, square_tokens])
        x = block(x, causal_mask=False)
        cls.append(x[:, 0])
        patches.append(x[:, 1:].flatten(1) @ proj)
    return torch.stack(cls), torch.stack(patches), torch.stack(attn)


def layer_measurements(vit, frames, targets, split, square_tokens, args, device, img_size) -> dict:
    """Probe R^2 per layer for each target, and CLS attention to the square patches."""
    n_tokens = vit.pos_embed.shape[1] - 1
    gen = torch.Generator().manual_seed(args.seed)
    proj = torch.randn(n_tokens * vit.pos_embed.shape[2], args.proj_dim, generator=gen) / args.proj_dim ** 0.5
    proj = proj.to(device)
    cls, patches, attn = [], [], []
    for i in range(0, len(frames), args.batch_size):
        pixels = preprocess_frames(frames[i : i + args.batch_size], img_size).to(device)
        c, p, a = trace_vit(vit, pixels, proj, square_tokens)
        cls.append(c.float().cpu()), patches.append(p.float().cpu()), attn.append(a.float().cpu())
    cls, patches, attn = torch.cat(cls, 1), torch.cat(patches, 1), torch.cat(attn, 1)  # layer-major

    out = {"layers": list(range(cls.shape[0]))}
    for name, y in targets.items():
        out[f"{name}_r2_cls"] = [ridge_r2(cls[l], y, split) for l in range(len(cls))]
    out["cube_xyz_r2_patches"] = [ridge_r2(patches[l], targets["cube_xyz"], split) for l in range(len(cls))]
    # attn: (L, F, heads, S) -> per square token, per block
    names = ["square", "action_square"][: attn.shape[-1]]
    for s, name in enumerate(names):
        out[f"attn_cls_to_{name}_mean_head"] = attn[..., s].mean((1, 2)).tolist()
        out[f"attn_cls_to_{name}_max_head"] = attn[..., s].mean(1).max(-1).values.tolist()
    out["attn_uniform"] = 1 / (n_tokens + 1)
    return out


# ----------------------------------------------------------------------------- predictor


@torch.no_grad()
def action_measurements(lewm, data, run_config, args, device, img_size, stamp_own, rng) -> dict:
    """action_share, action_over_motion and shuffled_over_true (see the module docstring)."""
    cfg = run_config["model"]
    fs, L, M, K = cfg["frameskip"], args.rollout_steps, args.starts, args.sequences
    obs, episodes = data["observations"], episode_ids(data)
    span = L * fs + fs
    valid = np.arange(len(obs) - span + 1)
    valid = valid[episodes[valid] == episodes[valid + span - 1]]
    starts = rng.choice(valid, M, replace=False)                          # (M,)
    others = rng.choice(valid, M * K)                                     # (M*K,) clips to borrow actions from

    mean = np.tile(run_config["action_mean"], fs)
    std = np.tile(run_config["action_std"], fs)

    def action_blocks(clip_starts: np.ndarray) -> torch.Tensor:  # (n, L, fs*A), normalized
        raw = data["actions"][clip_starts[:, None] + np.arange(L * fs)].reshape(len(clip_starts), L, -1)
        return torch.from_numpy(((raw - mean) / std).astype(np.float32))

    def encode(frames: np.ndarray) -> torch.Tensor:  # (n, H, W, 3) -> (n, D)
        out = [lewm.encode(preprocess_frames(frames[i : i + args.batch_size], img_size)[:, None].to(device))[:, 0]
               for i in range(0, len(frames), args.batch_size)]
        return torch.cat(out).float().cpu()

    def rollout_final(e0: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:  # (n, D), (n, L, fs*A) -> (n, D)
        out = [lewm.rollout(e0[i : i + args.batch_size, None].to(device), acts[i : i + args.batch_size].to(device))[:, -1]
               for i in range(0, len(e0), args.batch_size)]
        return torch.cat(out).float().cpu()

    z0 = encode(stamp_own(obs[starts], starts))                           # (M, D)
    zL = encode(stamp_own(obs[starts + L * fs], starts + L * fs))         # (M, D) true frame after L blocks
    pred_true = rollout_final(z0, action_blocks(starts))                  # (M, D)
    pred_alt = rollout_final(z0.repeat_interleave(K, 0), action_blocks(others)).view(M, K, -1)  # (M, K, D)

    spread = pred_alt - pred_alt.mean(1, keepdim=True)                    # action-driven deviations
    action_share = spread.pow(2).sum(-1).mean() / pred_alt.reshape(M * K, -1).var(0, unbiased=False).sum()
    err_true = (pred_true - zL).pow(2).sum(-1).mean()
    err_alt = (pred_alt[:, 0] - zL).pow(2).sum(-1).mean()
    # Same start, so the square color cancels: action-driven spread vs how far the scene really moved.
    action_over_motion = spread.pow(2).sum(-1).mean() / (zL - z0).pow(2).sum(-1).mean()

    return {
        "action_share": float(action_share),
        "shuffled_over_true": float(err_alt / err_true),
        "err_true": float(err_true),
        "err_shuffled": float(err_alt),
        "action_over_motion": float(action_over_motion),
    }


# ----------------------------------------------------------------------------- main


def main():
    args = parse_args()
    out = Path(args.checkpoint).with_name(f"mech_{Path(args.checkpoint).stem}.json")
    if out.exists() and not args.force:
        print(f"{out} exists, skipping (--force to redo)")
        return
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    run_config, cfg = ckpt["config"], ckpt["config"]["model"]
    train_cfg = run_config["train"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    lewm = model.level1 if cfg.get("model") == "hjepa" else model
    vit, img_size = lewm.encoder.vit, cfg["img_size"]
    size, mode = train_cfg["square_size"], train_cfg["square_mode"]

    data = load_split(train_cfg["dataset"], Path(args.data_dir), "val")
    qpos = np.load(Path(args.data_dir) / f"{train_cfg['dataset']}-val.npz")["qpos"]  # (N, 21)
    obs, episodes = data["observations"], episode_ids(data)
    action_sq = action_colors(data, cfg["frameskip"]) if mode == "episode_action" else None
    own = square_colors(data, mode, train_cfg["seed"] + 1)               # (N, 3) or None

    def stamp_own(frames: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Copy of frames (n, H, W, 3) stamped the way the model saw them in training."""
        frames = np.array(frames)
        if own is not None:
            stamp_square(frames, own[idx], size)
        if action_sq is not None:
            stamp_action_square(frames, action_sq[idx], size)
        return frames

    # Layers and attention: frames with a random top-left square (+ true action square).
    idx = np.sort(rng.choice(len(obs), args.probe_frames, replace=False))
    colors = rng.integers(0, 256, size=(len(idx), 3), dtype=np.uint8)
    frames = stamp_square(np.array(obs[idx]), colors, size)
    targets = {"cube_xyz": torch.from_numpy(qpos[idx, CUBE_XYZ]),
               "square_rgb": torch.from_numpy(colors.astype(np.float32))}
    square_tokens = [1]                                                   # token 0 is CLS; patch (0, 0) is 1
    if action_sq is not None:
        stamp_action_square(frames, action_sq[idx], size)
        targets["action_rgb"] = torch.from_numpy(action_sq[idx].astype(np.float32))
        square_tokens.append(1 + img_size // cfg["patch_size"] - 1)       # patch (0, last column)
    split = np.select([episodes[idx] % 5 == 0, episodes[idx] % 5 == 1], [2, 1], 0)  # 60/20/20 by episode
    layers = layer_measurements(vit, frames, targets, split, square_tokens, args, device, img_size)

    actions = action_measurements(lewm, data, run_config, args, device, img_size, stamp_own, rng)

    summary = {"checkpoint": str(args.checkpoint), "square_mode": mode, "step": ckpt.get("step"),
               "layers": layers, "actions": actions, "args": vars(args)}
    out.write_text(json.dumps(summary, indent=2))
    last = len(layers["layers"]) - 1
    print(f"cube R2 last layer: CLS {layers['cube_xyz_r2_cls'][last]:.2f}  patches "
          f"{layers['cube_xyz_r2_patches'][last]:.2f}  best patches {max(layers['cube_xyz_r2_patches']):.2f}")
    print(f"square R2 CLS by layer {[round(v, 2) for v in layers['square_rgb_r2_cls']]}")
    print(f"CLS->square attention (max head) {[round(v, 3) for v in layers['attn_cls_to_square_max_head']]}")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in actions.items()})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
