"""SHD loading, clean-protocol splits and GPU-side augmentation.

Design points (see docs/CLEAN_PROTOCOL.md):

* The official SHD release has a train file and a test file only. The test
  file contains speakers that never appear in the train file, so a validation
  set drawn at random from the train file shares speakers with training and
  saturates near 99% (observed in the v17 logs) while test sits at 91-93%.
  It therefore cannot rank checkpoints. We hold out whole training speakers
  instead (speaker-disjoint validation), which reproduces the unseen-speaker
  shift that the test set measures.
* The raster is binned once into (N, T, C) uint8 counts and cached outside
  the repository. Channel pooling (700 -> 700/pool) sums adjacent cochlear
  channels.
* Augmentations operate on the binned tensor on the GPU so that a whole
  epoch needs no host round trips.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

N_RAW_CHANNELS = 700
N_CLASSES = 20


@dataclass
class ShdArrays:
    x: torch.Tensor          # (N, T, C) uint8 counts
    y: torch.Tensor          # (N,) int64
    speaker: torch.Tensor    # (N,) int64


def _bin_file(path: Path, dt_ms: float, t_max_ms: float, pool: int) -> ShdArrays:
    import h5py

    n_t = int(round(t_max_ms / dt_ms))
    n_c = N_RAW_CHANNELS // pool
    with h5py.File(path, "r") as f:
        times = f["spikes"]["times"][:]
        units = f["spikes"]["units"][:]
        labels = np.asarray(f["labels"][:], dtype=np.int64)
        speakers = np.asarray(f["extra"]["speaker"][:], dtype=np.int64)
    n = len(labels)
    out = np.zeros((n, n_t, n_c), dtype=np.uint16)
    for i in range(n):
        ts = np.asarray(times[i], dtype=np.float64)
        us = np.asarray(units[i], dtype=np.int64)
        b = np.floor(ts * 1000.0 / dt_ms).astype(np.int64)
        m = (b >= 0) & (b < n_t) & (us >= 0) & (us < N_RAW_CHANNELS)
        np.add.at(out[i], (b[m], us[m] // pool), 1)
    out = np.minimum(out, 255).astype(np.uint8)
    return ShdArrays(torch.from_numpy(out), torch.from_numpy(labels), torch.from_numpy(speakers))


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(data_dir: Path, split: str, dt_ms: float, t_max_ms: float, pool: int,
               cache_dir: Optional[Path]) -> ShdArrays:
    """Load 'train' or 'test' as binned counts, using a cache when given."""
    src = Path(data_dir) / f"shd_{split}.h5"
    if not src.exists():
        alt = Path(data_dir) / "SHD" / f"shd_{split}.h5"
        if alt.exists():
            src = alt
        else:
            raise FileNotFoundError(f"SHD file not found: {src}")
    key = f"shd_{split}_dt{dt_ms:g}_T{t_max_ms:g}_p{pool}.pt"
    if cache_dir is not None:
        cache = Path(cache_dir) / key
        if cache.exists():
            d = torch.load(cache)
            return ShdArrays(d["x"], d["y"], d["speaker"])
    arr = _bin_file(src, dt_ms, t_max_ms, pool)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"x": arr.x, "y": arr.y, "speaker": arr.speaker}, Path(cache_dir) / key)
    return arr


# ---------------------------------------------------------------------------
# Clean-protocol validation split
# ---------------------------------------------------------------------------

def choose_val_speakers(train_speakers: np.ndarray, test_speakers: np.ndarray,
                        target_fraction: float = 0.15, max_speakers: int = 2) -> List[int]:
    """Deterministic speaker hold-out rule, fixed before any training run.

    Among subsets of at most `max_speakers` training speakers, pick the one
    whose share of training samples is closest to `target_fraction` (ties:
    fewer speakers, then lexicographically smallest ids). Only the training
    file is used to compute shares; the test file is consulted for nothing
    but reporting which test speakers are unseen.
    """
    del test_speakers  # not used for the decision
    ids, counts = np.unique(train_speakers, return_counts=True)
    total = counts.sum()
    best: Tuple[float, int, Tuple[int, ...]] = (1e9, 99, ())
    for k in range(1, max_speakers + 1):
        for combo in combinations(range(len(ids)), k):
            frac = counts[list(combo)].sum() / total
            cand = (abs(frac - target_fraction), k, tuple(int(ids[c]) for c in combo))
            if cand < best:
                best = cand
    return list(best[2])


def speaker_folds(train_speakers: np.ndarray, n_folds: int = 5) -> List[List[int]]:
    """Deterministic speaker folds for cross-validation, fixed before any run.

    Speakers are sorted by training-sample count (descending, ties by id); the
    i-th largest is paired with the i-th smallest, and so on, which balances
    the fold sizes. With the 10 SHD training speakers and n_folds = 5 every
    fold holds out exactly two speakers. Only the train file is used.
    """
    ids, counts = np.unique(train_speakers, return_counts=True)
    order = sorted(range(len(ids)), key=lambda i: (-counts[i], ids[i]))
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    lo, hi, f = 0, len(order) - 1, 0
    while lo <= hi:
        folds[f % n_folds].append(int(ids[order[lo]]))
        if hi != lo:
            folds[f % n_folds].append(int(ids[order[hi]]))
        lo, hi, f = lo + 1, hi - 1, f + 1
    return [sorted(x) for x in folds]


def make_split(train: ShdArrays, test: ShdArrays, mode: str, val_fraction: float,
               split_seed: int, val_fold: int = 0, n_folds: int = 5) -> Dict[str, object]:
    """Return train/val indices and a description of the split.

    mode = 'speaker': hold out whole speakers (default, see module doc).
    mode = 'fold'   : speaker-fold cross-validation; fold `val_fold` of
                      `n_folds` (see speaker_folds) is held out.
    mode = 'random' : stratified random sample hold-out (for comparison only).
    mode = 'all'    : no validation; every training speaker is used for
                      training (only with a checkpoint rule fixed beforehand).
    """
    spk_tr = train.speaker.numpy()
    spk_te = test.speaker.numpy()
    if mode == "all":
        val_spk = []
        is_val = np.zeros(len(spk_tr), dtype=bool)
    elif mode == "fold":
        val_spk = speaker_folds(spk_tr, n_folds)[val_fold]
        is_val = np.isin(spk_tr, val_spk)
    elif mode == "speaker":
        val_spk = choose_val_speakers(spk_tr, spk_te, target_fraction=val_fraction)
        is_val = np.isin(spk_tr, val_spk)
    elif mode == "random":
        rng = np.random.default_rng(split_seed)
        is_val = np.zeros(len(spk_tr), dtype=bool)
        y = train.y.numpy()
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            is_val[idx[: int(round(len(idx) * val_fraction))]] = True
        val_spk = []
    else:
        raise ValueError(mode)
    tr_idx = np.flatnonzero(~is_val)
    va_idx = np.flatnonzero(is_val)
    train_spk_set = sorted(set(spk_tr.tolist()))
    test_spk_set = sorted(set(spk_te.tolist()))
    unseen = sorted(set(test_spk_set) - set(train_spk_set))
    unseen_frac = float(np.isin(spk_te, unseen).mean()) if unseen else 0.0
    digest = hashlib.sha1(np.asarray(va_idx, dtype=np.int64).tobytes()).hexdigest()[:16]
    info = {
        "mode": mode,
        "val_speakers": val_spk,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(spk_te)),
        "val_fraction_actual": round(len(va_idx) / len(spk_tr), 4),
        "train_file_speakers": train_spk_set,
        "test_file_speakers": test_spk_set,
        "test_speakers_unseen_in_train_file": unseen,
        "test_fraction_from_unseen_speakers": round(unseen_frac, 4),
        "val_index_sha1_16": digest,
        "split_seed": split_seed if mode == "random" else None,
        "val_fold": val_fold if mode == "fold" else None,
        "n_folds": n_folds if mode == "fold" else None,
    }
    return {"train_idx": tr_idx, "val_idx": va_idx, "info": info}


# ---------------------------------------------------------------------------
# GPU augmentation on binned counts
# ---------------------------------------------------------------------------

def augment(x: torch.Tensor, gen: torch.Generator, ch_shift: int = 0, time_stretch: float = 0.0,
            drop_ch: float = 0.0, drop_t: float = 0.0) -> torch.Tensor:
    """x: (B, T, C) float counts on device. Returns an augmented copy.

    ch_shift     : random integer frequency shift in [-ch_shift, ch_shift]
                   per sample (zero fill). Mimics speaker pitch/formant shift.
    time_stretch : random factor in [1 - s, 1 + s], nearest-bin resampling.
    drop_ch      : probability that a channel is silenced for the sample.
    drop_t       : probability that a time bin is silenced for the sample.
    """
    b, t, c = x.shape
    dev = x.device
    if time_stretch > 0.0:
        f = 1.0 + (torch.rand(b, 1, device=dev, generator=gen) * 2.0 - 1.0) * time_stretch
        src = torch.arange(t, device=dev).float().unsqueeze(0) / f
        src = src.round().long()
        valid = (src < t).float().unsqueeze(-1)
        src = src.clamp_max(t - 1)
        x = torch.gather(x, 1, src.unsqueeze(-1).expand(b, t, c)) * valid
    if ch_shift > 0:
        s = torch.randint(-ch_shift, ch_shift + 1, (b, 1), device=dev, generator=gen)
        src = torch.arange(c, device=dev).unsqueeze(0) - s
        valid = ((src >= 0) & (src < c)).float().unsqueeze(1)
        src = src.clamp(0, c - 1)
        x = torch.gather(x, 2, src.unsqueeze(1).expand(b, t, c)) * valid
    if drop_ch > 0.0:
        x = x * (torch.rand(b, 1, c, device=dev, generator=gen) >= drop_ch).float()
    if drop_t > 0.0:
        x = x * (torch.rand(b, t, 1, device=dev, generator=gen) >= drop_t).float()
    return x


def split_summary_json(info: Dict[str, object]) -> str:
    return json.dumps(info, indent=2, sort_keys=True)
