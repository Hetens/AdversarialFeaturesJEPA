"""Fixed-length LeWM training clips from an OGBench visual dataset.

Each item is ``history_size + num_preds`` frames spaced ``frameskip`` steps
apart, all from one episode. The ``frameskip`` raw actions following each kept
frame are concatenated into that frame's action vector. The corner square is
stamped per item, so the source arrays are never copied or modified.

Shape symbols: N raw frames, E episodes, A raw action dim (5 for cube),
T = history_size + num_preds frames per clip, H x W native image size (64 x 64),
S = img_size when resizing.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

SQUARE_MODES = ("baseline", "episode", "frame", "episode_action")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # (1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)  # (1, 3, 1, 1)


def episode_ends(dataset: dict) -> np.ndarray:
    """Boolean mask of each episode's last frame, shape (N,).

    Compact datasets set ``terminals`` on the last *two* frames of an episode,
    so ``valids == 0`` is the reliable marker there.
    """
    if "valids" in dataset:
        return np.asarray(dataset["valids"]) == 0
    return np.asarray(dataset["terminals"]).astype(bool)

def episode_ids(dataset: dict) -> np.ndarray:
    """Episode index for every frame, shape (N,), values 0..E-1."""
    ends = episode_ends(dataset)
    return np.concatenate([[0], np.cumsum(ends[:-1])])


def square_colors(dataset: dict, mode: str, seed: int = 0) -> np.ndarray | None:
    """Per-frame RGB colors of the corner square, shape (N, 3), or None for baseline.

    ``episode``: one random color per episode (the predictable slow feature).
    ``frame``: an independent random color every frame (the matched control).
    ``episode_action``: the episode color, like ``episode``; the second square that
    shows the actions comes from ``action_colors``.
    """
    if mode not in SQUARE_MODES:
        raise ValueError(f"square mode must be one of {SQUARE_MODES}, got {mode!r}")
    if mode == "baseline":
        return None
    rng = np.random.default_rng(seed)
    episodes = episode_ids(dataset)
    if mode in ("episode", "episode_action"):
        # (E, 3) table indexed by each frame's episode -> (N, 3)
        return rng.integers(0, 256, size=(episodes[-1] + 1, 3), dtype=np.uint8)[episodes]
    return rng.integers(0, 256, size=(len(episodes), 3), dtype=np.uint8)


def action_colors(dataset: dict, window: int = 5) -> np.ndarray:
    """Per-frame RGB of the action square, shape (N, 3) uint8.

    Frame k shows the mean of the ``window`` raw actions that led into it,
    a[k - window], ..., a[k - 1], counting only actions from the same episode. The
    xyz part of that mean, in [-1, 1], becomes RGB: -1 -> 0, 0 -> 128, +1 -> 255.
    With window = frameskip, the square on model frame t + 1 shows the mean of the
    action block that moved the scene from frame t to t + 1, so an inverse-dynamics
    head can read most of that block off the square instead of off the robot.
    """
    xyz = np.clip(np.asarray(dataset["actions"], dtype=np.float64)[:, :3], -1, 1)  # (N, 3)
    episodes = episode_ids(dataset)                                                   # (N,)
    first = np.searchsorted(episodes, episodes)              # index of each frame's episode start
    k = np.arange(len(episodes))
    lo = np.maximum(first, k - window)                       # oldest action still in the window
    csum = np.concatenate([np.zeros((1, 3)), np.cumsum(xyz, axis=0)])  # csum[k] = sum of a[0..k-1]
    count = (k - lo)[:, None]
    mean = np.where(count > 0, (csum[k] - csum[lo]) / np.maximum(count, 1), 0.0)  # (N, 3)
    return np.round(127.5 + 127.5 * mean).astype(np.uint8)


def action_stats(dataset: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean and std of the raw actions, each shape (A,)."""
    actions = np.asarray(dataset["actions"], dtype=np.float32)
    return actions.mean(0), actions.std(0) + 1e-6


def stamp_square(frames: np.ndarray, colors: np.ndarray, size: int = 5) -> np.ndarray:
    """Write each frame's color into its top-left size x size corner, in place.

    frames: (T, H, W, 3) uint8, colors: (T, 3) uint8.
    """
    frames[:, :size, :size, :] = colors[:, None, None, :]  # (T, 3) -> (T, 1, 1, 3)
    return frames


def stamp_action_square(frames: np.ndarray, colors: np.ndarray, size: int = 5) -> np.ndarray:
    """Same as stamp_square, in the top-right corner (the action square)."""
    frames[:, :size, -size:, :] = colors[:, None, None, :]
    return frames


def preprocess_frames(frames: np.ndarray, img_size: int | None = None) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, H, W) float, ImageNet-normalized; (T, 3, S, S) if resized."""
    pixels = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div_(255)
    if img_size is not None and pixels.shape[-1] != img_size:
        pixels = F.interpolate(
            pixels,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
    return (pixels - IMAGENET_MEAN) / IMAGENET_STD


class ClipDataset(Dataset):
    """Clips of ``{"pixels": (T, 3, H, W) float, "action": (T, frameskip * A) float}``.

    Pass the train split's ``action_stats`` as ``stats`` when building the
    validation dataset so both are normalized identically.
    """

    def __init__(
        self,
        dataset: dict,
        history_size: int = 3,
        num_preds: int = 1,
        frameskip: int = 5,
        square_mode: str = "baseline",
        square_size: int = 5,
        seed: int = 0,
        stats: tuple[np.ndarray, np.ndarray] | None = None,
        img_size: int | None = None,
    ):
        self.observations = dataset["observations"]  # (N, H, W, 3) uint8
        self.actions = np.asarray(dataset["actions"], dtype=np.float32)  # (N, A)
        self.num_frames = history_size + num_preds  # T
        self.frameskip = frameskip
        self.square_size = square_size
        self.img_size = img_size
        self.colors = square_colors(dataset, square_mode, seed)  # (N, 3) uint8 or None
        # (N, 3) uint8 or None: the second square, showing the last frameskip actions
        self.action_colors = action_colors(dataset, frameskip) if square_mode == "episode_action" else None

        # Raw steps one clip consumes: frames at start, start+fs, ..., start+(T-1)*fs,
        # plus the fs actions after the last of them, i.e. start .. start+T*fs-1.
        # A start is valid only if that whole range lies inside one episode.
        self.span = self.num_frames * frameskip
        episodes = episode_ids(dataset)  # (N,)
        starts = np.arange(len(episodes) - self.span + 1)  # (N - span + 1,)
        self.starts = starts[episodes[starts] == episodes[starts + self.span - 1]]  # (num_clips,)

        mean, std = stats if stats is not None else action_stats(dataset)  # (A,), (A,)
        # tiled to match the concatenated action vector: (fs * A,)
        self.action_mean = torch.from_numpy(np.tile(mean, frameskip)).float()
        self.action_std = torch.from_numpy(np.tile(std, frameskip)).float()

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[idx])
        frame_idx = start + self.frameskip * np.arange(self.num_frames)  # (T,)

        # Fancy indexing returns a copy, so stamping never touches the source.
        frames = self.observations[frame_idx]  # (T, H, W, 3) uint8
        if self.colors is not None:
            stamp_square(frames, self.colors[frame_idx], self.square_size)
        if self.action_colors is not None:
            stamp_action_square(frames, self.action_colors[frame_idx], self.square_size)
        pixels = preprocess_frames(frames, self.img_size)  # (T, 3, H, W) or (T, 3, S, S)

        # (span, A) -> (T, fs * A): row k holds the fs raw actions after kept frame k
        action = torch.from_numpy(
            self.actions[start : start + self.span].reshape(self.num_frames, -1)
        )
        action = (action - self.action_mean) / self.action_std  # (T, fs * A)
        return {"pixels": pixels, "action": action}
