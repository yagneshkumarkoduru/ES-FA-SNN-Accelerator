"""Offline committee + TTA evaluation for v17-class checkpoints (RSFA + HPI + CSMR).

Loads saved member states from cloud run directories and evaluates combination
strategies entirely on local CPU (no cloud compute):

  1. per-member raw accuracy and firing rate
  2. committee: normalized output averaging over healthy members
  3. committee + event-drop TTA (K masked copies per view)
  4. committee + temporal-warp TTA (fixed speed factors, ours)
  5. committee + combined TTA (warp factors x event-drop copies)

Member sources per run directory:
  - seed_<seed>_ema.pt            (EMA deployment state, written by train_seed)
  - seed_<seed>.ckpt.pt "best_state"  (best-validation snapshot)

Member spec: "42:ema", "123:best" etc. Example:

    py -3 experiments/committee_tta_eval_v17.py \
        --run-dirs results/cloud_v17_20260924_185307/results/shd_v17_rsfa \
        --members 42:ema,42:best \
        --warps 0.95,1.0,1.05 --tta 4

The event-drop TTA mirrors the accelerator's event-loss fault model; the
temporal-warp TTA evaluates each sample at slightly different speech rates.
Both are inference-only and cost no training compute.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_shd_v17 import (  # noqa: E402
    FIXED_EVAL_SEED,
    SRNNv17,
    event_drop,
    make_loaders,
)


def _find_member(run_dirs: List[Path], seed: int, kind: str) -> Path:
    for run_dir in run_dirs:
        if kind == "ema":
            path = run_dir / f"seed_{seed}_ema.pt"
        else:
            path = run_dir / f"seed_{seed}.ckpt.pt"
        if path.exists():
            return path
    raise FileNotFoundError(f"member seed {seed} ({kind}) not found in {[str(d) for d in run_dirs]}")


def _load_member_state(path: Path, kind: str) -> Dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if kind == "ema":
        return payload
    state = payload.get("best_state")
    if state is None:
        raise ValueError(f"checkpoint {path} has no best_state")
    return state


def _build_model(state: Dict[str, torch.Tensor], device: torch.device) -> SRNNv17:
    n_hidden = int(state["i_2_h1.weight"].shape[0])
    n_layers = 2 if "h1_2_h2.weight" in state else 1
    if "h2_2_h3.weight" in state:
        n_layers = 3
    model = SRNNv17(
        n_hidden=n_hidden,
        n_layers=n_layers,
        sum_start=11,
        resonant=True,
        heterogeneous=True,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def warp_batch(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Fixed-factor temporal warp: stretch/compress time, crop/pad to original T."""
    if abs(factor - 1.0) < 1e-6:
        return x
    B, T, F_dim = x.shape
    new_t = max(1, int(round(T * factor)))
    xw = F.interpolate(x.permute(0, 2, 1), size=new_t, mode="linear", align_corners=False)
    if new_t >= T:
        xw = xw[:, :, :T]
    else:
        xw = F.pad(xw, (0, T - new_t))
    return xw.permute(0, 2, 1)


def evaluate_member(
    model: SRNNv17, loader: DataLoader, device: torch.device, eval_seed: int,
) -> Tuple[float, float]:
    gen = torch.Generator(device=str(device))
    gen.manual_seed(eval_seed)
    correct = total = 0
    fr_sum = 0.0
    batches = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            logits = model(x, gen=gen)
            correct += int((logits.argmax(1) == y).sum().item())
            total += y.size(0)
            if model.last_firing_rate is not None:
                fr_sum += model.last_firing_rate
                batches += 1
    return correct / max(1, total), fr_sum / max(1, batches)


def committee_eval(
    models: List[SRNNv17],
    loader: DataLoader,
    device: torch.device,
    copies: int,
    warps: List[float],
    drop_time_prob: float,
    drop_neuron_prob: float,
    seed: int,
) -> float:
    """Committee with combined TTA: each member contributes one base view plus
    (copies - 1) event-drop copies per warp factor. Member outputs are row
    normalized before averaging."""
    gen = torch.Generator(device=str(device))
    gen.manual_seed(seed)
    rng = random.Random(seed)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            accum = None
            for m in models:
                out = None
                for f in warps:
                    xf = warp_batch(x, f)
                    o = m(xf, gen=gen)
                    for _ in range(max(0, copies - 1)):
                        xm = event_drop(xf, drop_time_prob, drop_neuron_prob, gen=gen, rng=rng)
                        o = o + m(xm, gen=gen)
                    out = o if out is None else out + o
                out = out / out.sum(dim=1, keepdim=True).clamp_min(1e-9)
                accum = out if accum is None else accum + out
            correct += int((accum.argmax(1) == y).sum().item())
            total += y.size(0)
    return correct / max(1, total)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline committee + TTA evaluation (v17-class)")
    p.add_argument("--run-dirs", type=str, required=True,
                   help="comma-separated run directories to search for member files")
    p.add_argument("--members", type=str, required=True,
                   help='comma-separated member specs, e.g. "42:ema,123:ema,999:best"')
    p.add_argument("--warps", type=str, default="1.0",
                   help="comma list of temporal-warp factors, e.g. 0.95,1.0,1.05")
    p.add_argument("--tta", type=int, default=1, help="event-drop copies per warp view")
    p.add_argument("--tta-drop-time", type=float, default=0.05)
    p.add_argument("--tta-drop-neuron", type=float, default=0.03)
    p.add_argument("--min-fr", type=float, default=0.002, help="member health floor")
    p.add_argument("--eval-repeats", type=int, default=1,
                   help="repeat the plain committee over N draws (mean/std reported)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dt-ms", type=float, default=4.0)
    p.add_argument("--t-max-ms", type=float, default=1000.0)
    p.add_argument("--data-dir", type=Path, default=Path("./data"))
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                   help="evaluation device; auto prefers cuda when available")
    p.add_argument("--out", type=Path, default=None,
                   help="report path (default: first run dir / offline_committee_v17.json)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    run_dirs = [Path(p) for p in args.run_dirs.split(",") if p.strip()]
    specs = [s.strip() for s in args.members.split(",") if s.strip()]
    warps = [float(w) for w in args.warps.split(",") if w.strip()]

    _, _, test_loader = make_loaders(args.data_dir, args.batch_size, args.dt_ms, args.t_max_ms, 0, 0.0, 0)

    members: List[SRNNv17] = []
    member_frs: List[float] = []
    labels: List[str] = []
    report: Dict[str, object] = {
        "run_dirs": [str(d) for d in run_dirs],
        "warps": warps,
        "tta_copies": args.tta,
        "members": [],
    }

    for idx, spec in enumerate(specs):
        seed_str, kind = spec.split(":")
        seed = int(seed_str)
        path = _find_member(run_dirs, seed, kind)
        state = _load_member_state(path, kind)
        model = _build_model(state, device)
        acc, fr = evaluate_member(model, test_loader, device, FIXED_EVAL_SEED + 10 + idx)
        members.append(model)
        member_frs.append(fr)
        labels.append(f"{seed}:{kind}")
        print(f"member {seed}:{kind}: acc {acc*100:.2f}% FR {fr:.4f}", flush=True)
        report["members"].append({"label": f"{seed}:{kind}", "acc": round(acc, 4), "fr": round(fr, 4)})  # type: ignore[union-attr]

    healthy = [i for i, fr in enumerate(member_frs) if fr >= args.min_fr]
    print(f"healthy members: {[labels[i] for i in healthy]}", flush=True)

    if len(healthy) < 2:
        print("need at least two healthy members for a committee", flush=True)
    else:
        sub = [members[i] for i in healthy]

        plain = committee_eval(sub, test_loader, device, 1, [1.0], args.tta_drop_time, args.tta_drop_neuron, FIXED_EVAL_SEED + 50)
        print(f"committee (no TTA): {plain*100:.2f}%", flush=True)
        report["committee_plain"] = round(plain, 4)
        report["committee_members"] = len(sub)

        if args.eval_repeats > 1:
            vals = []
            for rep in range(args.eval_repeats):
                acc = committee_eval(sub, test_loader, device, 1, [1.0], args.tta_drop_time, args.tta_drop_neuron, FIXED_EVAL_SEED + 300 + 17 * rep)
                vals.append(acc)
                print(f"committee draw {rep+1}/{args.eval_repeats}: {acc*100:.2f}%", flush=True)
            mean = sum(vals) / len(vals)
            std = (sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
            print(f"committee over {len(vals)} draws: {mean*100:.2f}% +/- {std*100:.2f}pp", flush=True)
            report["committee_repeats_mean"] = round(mean, 4)
            report["committee_repeats_std"] = round(std, 4)

        if args.tta > 1:
            acc = committee_eval(sub, test_loader, device, args.tta, [1.0], args.tta_drop_time, args.tta_drop_neuron, FIXED_EVAL_SEED + 100 + args.tta)
            print(f"committee + event-drop TTA{args.tta}: {acc*100:.2f}%", flush=True)
            report["committee_tta_drop"] = round(acc, 4)

        if len(warps) > 1 or abs(warps[0] - 1.0) > 1e-6:
            acc = committee_eval(sub, test_loader, device, 1, warps, args.tta_drop_time, args.tta_drop_neuron, FIXED_EVAL_SEED + 200)
            print(f"committee + warp TTA{warps}: {acc*100:.2f}%", flush=True)
            report["committee_tta_warp"] = round(acc, 4)

            if args.tta > 1:
                acc = committee_eval(sub, test_loader, device, args.tta, warps, args.tta_drop_time, args.tta_drop_neuron, FIXED_EVAL_SEED + 400)
                print(f"committee + warp x event-drop TTA: {acc*100:.2f}%", flush=True)
                report["committee_tta_both"] = round(acc, 4)

    out_path = args.out if args.out is not None else (run_dirs[0] / "offline_committee_v17.json")
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
