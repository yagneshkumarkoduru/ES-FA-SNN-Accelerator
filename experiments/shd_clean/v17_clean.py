"""Clean-protocol re-run of the v17 recipe (RSFA + HPI + CSMR).

The model class, initialisation, optimiser and schedule are imported from
experiments/benchmark_shd_v17.py unchanged. What changes is the protocol:

* validation = held-out training speakers (data.make_split, mode 'speaker')
  instead of a 5% random sample of the train file (which shares speakers
  with training and reads 98-99.5% while test reads 91-93%);
* the test file is not evaluated during training (v17 evaluated it every
  epoch and reported 'best test');
* the deployed model is chosen on validation among {raw weights at the best
  validation epoch, EMA weights at the best validation epoch}; test is
  evaluated once on that choice (plus, separately labelled, the TTA8 and
  int16 readings of the same weights as in v17).

For speed the forward pass is re-implemented without the per-time-step
.item() host synchronisations of the original (same equations; checked
against the original forward in tests/test_shd_clean_intexact.py).
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import REPO_ROOT, environment, git_state, now_iso, sanitized_command, write_json  # noqa: E402
from data import file_md5, load_split, make_split  # noqa: E402
import benchmark_shd_v17 as v17  # noqa: E402


def fast_forward(self: v17.SRNNv17, x: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Same equations as SRNNv17.forward, without per-step host syncs."""
    batch, timesteps, _ = x.shape
    device = x.device
    mem1, spike1, w1, wp1 = self.rsfa1.initial_state(batch, device, gen=gen)
    if self.n_layers >= 2:
        mem2, spike2, w2, wp2 = self.rsfa2.initial_state(batch, device, gen=gen)
    if self.n_layers >= 3:
        mem3, spike3, w3, wp3 = self.rsfa3.initial_state(batch, device, gen=gen)
    mem_o = torch.rand(batch, v17.N_CLASSES, device=device, generator=gen)
    out = torch.zeros(batch, v17.N_CLASSES, device=device)
    in1 = self.i_2_h1(x)  # (B, T, H): Linear applied per time step, batched
    spike_total = torch.zeros((), device=device)
    alpha_o = torch.exp(-1.0 / self.tau_m_o)
    for t in range(timesteps):
        h1 = in1[:, t] + self.h1_2_h1(spike1)
        mem1, spike1, w1, wp1 = self.rsfa1(h1, mem1, spike1, w1, wp1)
        spike_total = spike_total + spike1.detach().sum()
        hs, hm = spike1, mem1
        if self.n_layers >= 2:
            h2 = self.h1_2_h2(spike1) + self.h2_2_h2(spike2)
            mem2, spike2, w2, wp2 = self.rsfa2(h2, mem2, spike2, w2, wp2)
            spike_total = spike_total + spike2.detach().sum()
            hs, hm = spike2, mem2
        if self.n_layers >= 3:
            h3 = self.h2_2_h3(spike2) + self.h3_2_h3(spike3)
            mem3, spike3, w3, wp3 = self.rsfa3(h3, mem3, spike3, w3, wp3)
            spike_total = spike_total + spike3.detach().sum()
            hs, hm = spike3, mem3
        comb = torch.cat([hs, torch.tanh(hm)], dim=-1)
        mem_o = mem_o * alpha_o + (1.0 - alpha_o) * self.h2o(comb)
        if t >= self.sum_start:
            out = out + F.softmax(mem_o, dim=1)
    self._spike_total = spike_total
    self._spike_units = float(batch * timesteps * self.n_hidden * self.n_layers)
    return out


class FastSRNNv17(v17.SRNNv17):
    forward = fast_forward  # type: ignore[assignment]

    @property
    def firing_rate(self) -> float:
        return float(self._spike_total) / max(1.0, self._spike_units)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--sum-start", type=int, default=11)
    p.add_argument("--dt-ms", type=float, default=4.0)
    p.add_argument("--t-max-ms", type=float, default=1000.0)
    p.add_argument("--no-heterogeneous", dest="heterogeneous", action="store_false")
    p.add_argument("--no-train-drop", dest="train_drop", action="store_false")
    p.add_argument("--split", default="speaker", choices=["speaker", "random"])
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=20261201)
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="v17_clean")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "shd_clean")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--no-test", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


@torch.no_grad()
def evaluate(model: FastSRNNv17, x: torch.Tensor, y: torch.Tensor, dev: torch.device, bs: int = 256) -> Dict[str, float]:
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(v17.FIXED_EVAL_SEED)
    correct = 0
    loss = 0.0
    spk = 0.0
    units = 0.0
    for i in range(0, len(y), bs):
        xb = x[i:i + bs].float()
        yb = y[i:i + bs]
        out = model(xb, gen=gen)
        loss += float(F.cross_entropy(out, yb, reduction="sum"))
        correct += int((out.argmax(1) == yb).sum())
        spk += float(model._spike_total)
        units += model._spike_units
    return {"acc": correct / len(y), "loss": loss / len(y), "rate": spk / max(1.0, units)}


@torch.no_grad()
def tta_eval(model: FastSRNNv17, x: torch.Tensor, y: torch.Tensor, dev: torch.device, copies: int, bs: int = 256) -> float:
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(v17.FIXED_EVAL_SEED + 1)
    rng = random.Random(v17.FIXED_EVAL_SEED + 1)
    correct = 0
    for i in range(0, len(y), bs):
        xb = x[i:i + bs].float()
        yb = y[i:i + bs]
        acc = model(xb, gen=gen)
        for _ in range(copies - 1):
            acc = acc + model(v17.event_drop(xb, 0.05, 0.03, gen=gen, rng=rng), gen=gen)
        correct += int((acc.argmax(1) == yb).sum())
    return correct / len(y)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    raw_argv = sys.argv if argv is None else [__file__, *argv]
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    train = load_split(args.data_dir, "train", args.dt_ms, args.t_max_ms, 1, args.cache_dir)
    test = load_split(args.data_dir, "test", args.dt_ms, args.t_max_ms, 1, args.cache_dir)
    split = make_split(train, test, args.split, args.val_fraction, args.split_seed)
    tr = torch.from_numpy(split["train_idx"])
    va = torch.from_numpy(split["val_idx"])
    # v17 uses a binary raster (load_shd_h5 sets 1 per occupied bin)
    x_tr = (train.x[tr] > 0).to(torch.uint8).to(dev)
    y_tr = train.y[tr].to(dev)
    x_va = (train.x[va] > 0).to(torch.uint8).to(dev)
    y_va = train.y[va].to(dev)
    print(f"[data] train {len(y_tr)} val {len(y_va)} speakers {split['info']['val_speakers']} "
          f"T={x_tr.shape[1]} ({time.time()-t0:.1f}s)", flush=True)

    model = FastSRNNv17(n_hidden=args.hidden, n_layers=args.layers, sum_start=args.sum_start,
                        resonant=True, heterogeneous=args.heterogeneous).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=args.eps)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ema: Optional[Dict[str, torch.Tensor]] = None
    ema_model = copy.deepcopy(model)

    out_json = Path(args.out) / args.tag / f"seed_{args.seed}.json"
    placeholders = {"<SHD_DIR>": str(args.data_dir), "<CACHE_DIR>": str(args.cache_dir) if args.cache_dir else None,
                    "<CKPT_DIR>": str(args.ckpt_dir) if args.ckpt_dir else None}
    record: Dict[str, object] = {
        "schema": "esfa-shd-clean-v1", "status": "running",
        "label": "SIMULATION (PyTorch training on real SHD data)",
        "recipe": "v17 RSFA + HPI + CSMR (experiments/benchmark_shd_v17.py model and optimiser)",
        "date_started": now_iso(), "command": sanitized_command(raw_argv, placeholders),
        "git": git_state(), "environment": environment(),
        "dataset": {"name": "SHD (Cramer et al. 2022)", "train_md5": file_md5(Path(args.data_dir) / "shd_train.h5"),
                    "test_md5": file_md5(Path(args.data_dir) / "shd_test.h5"), "dt_ms": args.dt_ms,
                    "t_max_ms": args.t_max_ms, "binary_raster": True},
        "split": split["info"], "seed": args.seed, "n_params": n_params,
        "args": {k: (f"<{k.upper()}>" if k in ("data_dir", "cache_dir", "ckpt_dir") else (str(v) if isinstance(v, Path) else v))
                 for k, v in vars(args).items() if k != "out"},
        "selection": {"metric": "val_acc over epochs for raw and EMA weights; deploy the higher"},
        "history": [],
    }
    best = {"raw": (-1.0, 9e9, 0, None), "ema": (-1.0, 9e9, 0, None)}
    n_tr = len(y_tr)
    for ep in range(args.epochs):
        lr_now = v17.lr_at(ep, args.epochs, args.warmup_epochs, args.lr, args.lr_min)
        for g in opt.param_groups:
            g["lr"] = lr_now
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_tr, device=dev)
        tl = tc = 0.0
        for bi in range(0, n_tr, args.batch_size):
            idx = perm[bi:bi + args.batch_size]
            xb = x_tr[idx].float()
            yb = y_tr[idx]
            if args.train_drop and random.random() < 0.5:
                xb = v17.event_drop(xb, 0.05, 0.03)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if not bool(torch.isfinite(loss)):
                continue
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            if ep >= args.warmup_epochs:
                with torch.no_grad():
                    sd = model.state_dict()
                    if ema is None:
                        ema = {k: v.detach().clone() for k, v in sd.items()}
                    else:
                        for k, v in sd.items():
                            if v.dtype.is_floating_point:
                                ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1 - args.ema_decay)
            tl += float(loss.detach()) * len(yb)
            tc += float((out.argmax(1) == yb).sum())
        ev = evaluate(model, x_va, y_va, dev)
        ev_e = None
        if ema is not None:
            ema_model.load_state_dict(ema)
            ev_e = evaluate(ema_model, x_va, y_va, dev)
        h = {"epoch": ep + 1, "train_loss": round(tl / n_tr, 4), "train_acc": round(tc / n_tr, 4),
             "val_acc": round(ev["acc"], 4), "val_loss": round(ev["loss"], 4), "val_rate": round(ev["rate"], 4),
             "ema_val_acc": round(ev_e["acc"], 4) if ev_e else None,
             "ema_val_loss": round(ev_e["loss"], 4) if ev_e else None,
             "lr": lr_now, "seconds": round(time.time() - t_ep, 1)}
        record["history"].append(h)
        for key, e, sd in (("raw", ev, model.state_dict()), ("ema", ev_e, ema)):
            if e is None:
                continue
            ba, bl, _, _ = best[key]
            if e["acc"] > ba or (e["acc"] == ba and e["loss"] < bl):
                best[key] = (e["acc"], e["loss"], ep + 1, {k: v.detach().clone() for k, v in sd.items()})
        print(f"ep {ep+1:3d} | tr {h['train_acc']*100:5.1f} | val {ev['acc']*100:5.2f} | ema "
              f"{(ev_e['acc']*100 if ev_e else 0):5.2f} | best raw {best['raw'][0]*100:5.2f}@{best['raw'][2]} "
              f"ema {best['ema'][0]*100:5.2f}@{best['ema'][2]} | FR {ev['rate']:.4f} | {h['seconds']}s", flush=True)
        if (ep + 1) % 5 == 0:
            write_json(out_json, record)

    choice = "ema" if (best["ema"][0], -best["ema"][1]) > (best["raw"][0], -best["raw"][1]) else "raw"
    acc, vloss, ep_sel, state = best[choice]
    final = FastSRNNv17(n_hidden=args.hidden, n_layers=args.layers, sum_start=args.sum_start,
                        resonant=True, heterogeneous=args.heterogeneous).to(dev)
    final.load_state_dict(state)
    record["selected"] = {"weights": choice, "epoch": ep_sel, "val_acc": round(acc, 4), "val_loss": round(vloss, 4),
                          "raw_best": {"val_acc": round(best["raw"][0], 4), "epoch": best["raw"][2]},
                          "ema_best": {"val_acc": round(best["ema"][0], 4), "epoch": best["ema"][2]}}
    if args.ckpt_dir is not None:
        d = Path(args.ckpt_dir) / args.tag
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state": state, "args": record["args"], "choice": choice}, d / f"seed_{args.seed}.pt")
    if not args.no_test:
        x_te = (test.x > 0).to(torch.uint8).to(dev)
        y_te = test.y.to(dev)
        te = evaluate(final, x_te, y_te, dev)
        tta = tta_eval(final, x_te, y_te, dev, args.tta)
        q = v17.int16_quantize(final, dev)
        q.__class__ = FastSRNNv17
        te16 = evaluate(q, x_te, y_te, dev)
        record["test"] = {"evaluated_once": True, "acc": round(te["acc"], 4), "loss": round(te["loss"], 4),
                          "rate": round(te["rate"], 4), "tta8_acc_same_weights": round(tta, 4),
                          "int16_acc_same_weights": round(te16["acc"], 4)}
        print(f"[test] {choice}@{ep_sel} acc {te['acc']*100:.2f} | tta {tta*100:.2f} | int16 {te16['acc']*100:.2f}", flush=True)
    else:
        record["test"] = {"evaluated_once": False}
    record["status"] = "done"
    record["date_finished"] = now_iso()
    record["wall_seconds"] = round(time.time() - t0, 1)
    write_json(out_json, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
