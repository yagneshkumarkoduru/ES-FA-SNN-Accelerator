"""Clean-protocol trainer for the DA-SNN family (learnable delays + adaptive LIF).

Protocol (docs/CLEAN_PROTOCOL.md, extended in docs/SOTA_PUSH.md):
* split mode (default): validation = held-out training speakers chosen by the
  fixed rule in experiments/shd_clean/data.py; the test file is not read
  during training. Checkpoint = best validation accuracy (tie: lower loss)
  over raw and EMA weights in epochs >= --select-from * epochs.
* full mode (--full-train): train on the whole train file with a schedule
  and weight choice fixed beforehand from split-mode validation results; the
  final-epoch weights are the model. No selection happens in this mode.
* The test-time-augmentation policy (--tta) and the delay form (--eval-hard)
  are fixed arguments, chosen beforehand on validation in screening runs.
* Test is evaluated exactly once per run, at the end, unless --no-test.
* Optional distillation (--teacher): teachers are earlier runs trained on the
  same training samples only; their outputs on the augmented training batch
  are the soft targets. No validation or test sample reaches the student
  through the teachers.

Outputs: <out>/<tag>/seed_<s>.json (record) and seed_<s>_probs.npz (validation
and test class scores under the fixed policy, for validation-only committee
construction); checkpoint in <ckpt-dir>/<tag>/seed_<s>.pt.
"""

from __future__ import annotations

import argparse
import copy
import math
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
sys.path.insert(0, str(HERE.parent / "shd_clean"))
from common import environment, git_state, now_iso, sanitized_command, write_json  # noqa: E402
from data import file_md5, load_split, make_split  # noqa: E402
import augment as A  # noqa: E402
from model import DASNN, NetConfig, SpeakerHead, count_params, param_groups
import torch.nn as nn  # noqa: E402


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--dt-ms", type=float, default=10.0)
    p.add_argument("--t-max-ms", type=float, default=1000.0)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--binary", action="store_true", help="clip counts to {0,1}")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--final-weights", default="ema", choices=["ema", "raw"], help="full-train mode only")
    # model
    p.add_argument("--hidden", default="256,256")
    p.add_argument("--neuron", default="adlif", choices=["lif", "adlif"])
    p.add_argument("--rec", default="0,0", help="comma list of 0/1 per hidden layer")
    p.add_argument("--max-delay", type=int, default=25)
    p.add_argument("--place-filters", type=int, default=0,
                   help="> 0: first hidden layer is place-tied (PlaceDelay); its width is set to filters * ceil(C/stride)")
    p.add_argument("--place-kernel", type=int, default=12)
    p.add_argument("--place-stride", type=int, default=4)
    p.add_argument("--no-readout-delay", dest="readout_delay", action="store_false")
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--no-bn", dest="bn", action="store_false")
    p.add_argument("--tau-u", default="1.0,2.5")
    p.add_argument("--tau-w", default="6,30")
    p.add_argument("--lif-tau", type=float, default=1.005)
    p.add_argument("--tau-out", type=float, default=1.005)
    p.add_argument("--surrogate", type=float, default=5.0)
    p.add_argument("--arch", default="dasnn", choices=["dasnn", "ssa"],
                   help="ssa = spiking self-attention backbone copied from the SG-FA project (ssa_model.py)")
    p.add_argument("--ssa-d", type=int, default=128)
    p.add_argument("--ssa-heads", type=int, default=4)
    p.add_argument("--ssa-win", type=int, default=16)
    p.add_argument("--ssa-depth", type=int, default=1)
    p.add_argument("--select-final", action="store_true",
                   help="deploy the final-epoch raw weights (rule fixed beforehand) instead of validation selection")
    # optimisation
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-pos", type=float, default=5e-2)
    p.add_argument("--lr-neuron", type=float, default=1e-2)
    p.add_argument("--lr-min-frac", type=float, default=1e-2)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--warmup", type=float, default=5.0, help="epochs")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--sigma-end", type=float, default=0.5, help="fraction of epochs when sigma reaches --sigma-min")
    p.add_argument("--sigma-min", type=float, default=0.5)
    p.add_argument("--loss", default="sumsoftmax", choices=["sumsoftmax", "logprob"])
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--select-from", type=float, default=0.5)
    # augmentation
    p.add_argument("--ch-shift", type=int, default=0)
    p.add_argument("--ch-warp", type=float, default=0.0)
    p.add_argument("--t-stretch", type=float, default=0.0)
    p.add_argument("--t-shift", type=int, default=0)
    p.add_argument("--blend", type=float, default=0.0)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--mixup-alpha", type=float, default=0.5)
    p.add_argument("--drop-bin", type=float, default=0.0)
    p.add_argument("--ch-mask", type=int, default=0)
    p.add_argument("--t-mask", type=int, default=0)
    p.add_argument("--drop-ch", type=float, default=0.0)
    p.add_argument("--aug-p", type=float, default=1.0)
    # distillation
    p.add_argument("--teacher", nargs="*", default=[], help="teacher checkpoint files (.pt)")
    p.add_argument("--kd-weight", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--teacher-temp", nargs="*", type=float, default=[],
                   help="per-teacher calibration temperature fitted on validation (committee.py); 1 = none")
    # speaker-adversarial training (gradient reversal on training-speaker identity)
    p.add_argument("--adv", type=float, default=0.0, help="max gradient-reversal strength (0 = off)")
    p.add_argument("--adv-weight", type=float, default=1.0)
    # evaluation
    p.add_argument("--tta", default="none", choices=["none", "warp3", "warp5", "shift3", "warpshift5"])
    p.add_argument("--eval-hard", action="store_true", help="evaluate with integer (rounded) delays")
    p.add_argument("--screen-policies", action="store_true",
                   help="also report validation accuracy of the selected weights under every TTA policy and delay form")
    # run
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tag", default="dasnn")
    p.add_argument("--out", type=Path, default=Path("results/shd_sota"))
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--no-test", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-train", type=int, default=0, help="debug: cap training samples")
    return p.parse_args(argv)


def floats(s: str) -> tuple:
    return tuple(float(v) for v in s.split(","))


def build_cfg(args: argparse.Namespace, n_in: int) -> NetConfig:
    hidden = [int(v) for v in str(args.hidden).split(",")]
    rec = [bool(int(v)) for v in str(args.rec).split(",")]
    if args.place_filters > 0:
        hidden[0] = args.place_filters * ((n_in - 1) // args.place_stride + 1)
    return NetConfig(n_in=n_in, hidden=hidden, neuron=args.neuron, recurrent=rec, max_delay=args.max_delay,
                     place_filters=args.place_filters, place_kernel=args.place_kernel, place_stride=args.place_stride,
                     readout_delay=args.readout_delay, dropout=args.dropout, batchnorm=args.bn,
                     surrogate_alpha=args.surrogate, tau_u=floats(args.tau_u), tau_w=floats(args.tau_w),
                     lif_tau=args.lif_tau, tau_out=args.tau_out)


class SSAWrap(nn.Module):
    """DASNN-compatible wrapper around the SG-FA spiking self-attention network (returns logits)."""
    returns_logits = True

    def __init__(self, cfg: Dict[str, object]):
        super().__init__()
        from ssa_model import SpikingAttnNet
        self.cfg_dict = dict(cfg)
        self.net = SpikingAttnNet(**{k: v for k, v in cfg.items() if k != "arch"})
        self.last_rate = torch.zeros(())
        self.sigma = 0.0

    def to_dict(self) -> Dict[str, object]:
        return self.cfg_dict

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def set_sigma(self, s: float) -> None:
        pass

    def set_hard(self, h: bool) -> None:
        pass

    def clamp_(self) -> None:
        pass


def build_model(cfg_dict: Dict[str, object]) -> nn.Module:
    if cfg_dict.get("arch") == "ssa":
        return SSAWrap(cfg_dict)
    cfg = NetConfig(**{k: (tuple(v) if k in ("tau_u", "tau_w", "a_range", "b_range") else v)
                       for k, v in cfg_dict.items() if k != "arch"})
    return DASNN(cfg)


def model_sigma(m: nn.Module) -> float:
    return float(m.layers[0].syn.sigma) if isinstance(m, DASNN) else 0.0


def to_probs(o: torch.Tensor, m: nn.Module) -> torch.Tensor:
    return F.softmax(o, dim=1) if getattr(m, "returns_logits", False) else o / o.sum(1, keepdim=True)


def load_model(path: Path, dev: torch.device) -> nn.Module:
    ck = torch.load(path, map_location=dev)
    m = build_model(ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    m.set_sigma(ck["sigma"])
    m.set_hard(ck.get("hard", False))
    m.eval()
    return m


@torch.no_grad()
def predict(model: DASNN, x: torch.Tensor, policy: str, bs: int = 512) -> torch.Tensor:
    """Return (N, 20) class probabilities (time-averaged softmax, averaged over TTA views)."""
    model.eval()
    outs = []
    for i in range(0, x.shape[0], bs):
        xb = x[i:i + bs].float()
        views = A.tta_views(xb, policy)
        acc = 0
        for v in views:
            o = model(v)
            acc = acc + to_probs(o, model)
        outs.append(acc / len(views))
    return torch.cat(outs)


def score(probs: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    return {"acc": float((probs.argmax(1) == y).float().mean()),
            "nll": float(F.nll_loss(torch.log(probs.clamp_min(1e-8)), y))}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    raw_argv = sys.argv if argv is None else [__file__, *argv]
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    t0 = time.time()

    train = load_split(args.data_dir, "train", args.dt_ms, args.t_max_ms, args.pool, args.cache_dir)
    test = load_split(args.data_dir, "test", args.dt_ms, args.t_max_ms, args.pool, args.cache_dir)
    split = make_split(train, test, "speaker", args.val_fraction, 0)
    if args.full_train:
        tr_idx = np.arange(len(train.y))
        va_idx = np.zeros(0, dtype=np.int64)
        split["info"]["mode"] = "full-train (no validation; schedule fixed from split-mode runs)"
    else:
        tr_idx, va_idx = split["train_idx"], split["val_idx"]
    if args.max_train:
        tr_idx = tr_idx[: args.max_train]

    def prep(x: torch.Tensor) -> torch.Tensor:
        x = x.to(dev)
        return (x > 0).to(torch.uint8) if args.binary else x

    x_tr = prep(train.x[torch.from_numpy(tr_idx)])
    y_tr = train.y[torch.from_numpy(tr_idx)].to(dev)
    x_va = prep(train.x[torch.from_numpy(va_idx)]) if len(va_idx) else None
    y_va = train.y[torch.from_numpy(va_idx)].to(dev) if len(va_idx) else None
    n_tr = len(y_tr)
    print(f"[data] train {n_tr} val {len(va_idx)} val speakers {split['info']['val_speakers']} "
          f"shape {tuple(x_tr.shape[1:])} ({time.time()-t0:.1f}s)", flush=True)

    if args.arch == "ssa":
        cfg_dict = {"arch": "ssa", "n_in": int(x_tr.shape[2]), "d": args.ssa_d, "heads": args.ssa_heads,
                    "win": args.ssa_win, "depth": args.ssa_depth, "core": "ssa", "n_cls": 20, "drop": args.dropout}
    else:
        cfg_dict = {"arch": "dasnn", **build_cfg(args, x_tr.shape[2]).to_dict()}
    model = build_model(cfg_dict).to(dev)
    groups = param_groups(model, args.lr, args.lr_pos, args.lr_neuron, args.wd)
    spk_head = None
    if args.adv > 0:
        spk_ids = torch.unique(train.speaker[torch.from_numpy(tr_idx)])
        lut = torch.full((int(train.speaker.max()) + 1,), -1, dtype=torch.long)
        lut[spk_ids] = torch.arange(len(spk_ids))
        s_tr = lut[train.speaker[torch.from_numpy(tr_idx)]].to(dev)
        spk_head = SpeakerHead(int(cfg_dict["hidden"][-1]), len(spk_ids)).to(dev)
        groups.append({"params": list(spk_head.parameters()), "lr": args.lr, "weight_decay": 0.0, "name": "adv"})
    opt = torch.optim.AdamW(groups)
    base_lr = [g["lr"] for g in opt.param_groups]
    ema_model = copy.deepcopy(model)
    ema_on = False

    aug = A.AugConfig(ch_shift=args.ch_shift, ch_warp=args.ch_warp, t_stretch=args.t_stretch, t_shift=args.t_shift,
                      blend_p=args.blend, mixup_p=args.mixup, mixup_alpha=args.mixup_alpha, drop_bin=args.drop_bin,
                      ch_mask=args.ch_mask, t_mask=args.t_mask, drop_ch=args.drop_ch, p_apply=args.aug_p)
    gen = torch.Generator(device=dev).manual_seed(10_000 + args.seed)
    # same-class partner table for blend
    by_class = [torch.nonzero(y_tr == c).flatten() for c in range(20)]
    n_by = torch.tensor([len(v) for v in by_class], device=dev)
    table = torch.zeros(20, int(n_by.max()), dtype=torch.long, device=dev)
    for c, v in enumerate(by_class):
        table[c, : len(v)] = v

    teachers = [load_model(Path(p), dev) for p in args.teacher]
    t_temps = list(args.teacher_temp) if args.teacher_temp else [1.0] * len(teachers)
    assert len(t_temps) == len(teachers), "one --teacher-temp per teacher"

    tag_dir = Path(args.out) / args.tag
    out_json = tag_dir / f"seed_{args.seed}.json"
    record: Dict[str, object] = {
        "schema": "esfa-shd-sota-v1", "status": "running",
        "label": "MEASURED (PyTorch training run on real SHD data; accuracy measured on the official test file)",
        "date_started": now_iso(),
        "command": sanitized_command(raw_argv, {"<SHD_DIR>": str(args.data_dir),
                                                "<CACHE_DIR>": str(args.cache_dir) if args.cache_dir else None,
                                                "<CKPT_DIR>": str(args.ckpt_dir) if args.ckpt_dir else None,
                                                "<OUT>": str(args.out)}),
        "git": git_state(), "environment": environment(),
        "dataset": {"name": "SHD (Cramer et al. 2022)", "train_md5": file_md5(Path(args.data_dir) / "shd_train.h5"),
                    "test_md5": file_md5(Path(args.data_dir) / "shd_test.h5"), "dt_ms": args.dt_ms,
                    "t_max_ms": args.t_max_ms, "pool": args.pool, "binary": args.binary},
        "split": split["info"], "mode": "full-train" if args.full_train else "split",
        "seed": args.seed, "model_cfg": cfg_dict, "params": count_params(model), "aug": aug.to_dict(),
        "teachers": [f"{Path(p).parent.name}/{Path(p).name}" for p in args.teacher],
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                 if k not in ("data_dir", "cache_dir", "ckpt_dir", "out", "teacher")},
        "history": [],
    }
    print(f"[model] params {record['params']} cfg {cfg_dict}", flush=True)

    steps_per_epoch = math.ceil(n_tr / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warm_steps = int(args.warmup * steps_per_epoch)
    sigma0 = args.max_delay / 2.0
    sigma_steps = max(1, int(args.sigma_end * total_steps))
    select_from = int(args.select_from * args.epochs)
    best = {"raw": (-1.0, 9e9, 0, None), "ema": (-1.0, 9e9, 0, None)}
    step = 0

    def sigma_at(st: int) -> float:
        f = min(1.0, st / sigma_steps)
        return float(sigma0 * (args.sigma_min / sigma0) ** f)

    for ep in range(args.epochs):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_tr, device=dev, generator=gen)
        tl = tc = 0.0
        for bi in range(0, n_tr, args.batch_size):
            if step < warm_steps:
                f_lr = (step + 1) / warm_steps
            else:
                pr = (step - warm_steps) / max(1, total_steps - warm_steps)
                f_lr = args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * pr))
            for g, b in zip(opt.param_groups, base_lr):
                g["lr"] = b * f_lr
            sig = sigma_at(step)
            model.set_sigma(sig)
            idx = perm[bi:bi + args.batch_size]
            xb = x_tr[idx].float()
            yb = y_tr[idx]
            partner = None
            if aug.blend_p > 0:
                r = (torch.rand(len(yb), device=dev, generator=gen) * n_by[yb]).long()
                partner = x_tr[table[yb, r]].float()
            if aug.any():
                xb = A.apply(xb, aug, gen, partner)
            y2, lam = None, 1.0
            if aug.mixup_p > 0 and float(torch.rand(1, device=dev, generator=gen)) < aug.mixup_p:
                xb, yb, y2, lam = A.mixup(xb, yb, aug, gen)
            out = model(xb)
            if args.loss == "sumsoftmax" or getattr(model, "returns_logits", False):
                logits = out
            else:
                logits = torch.log((out / out.sum(1, keepdim=True)).clamp_min(1e-8))
            loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
            if y2 is not None:
                loss = lam * loss + (1 - lam) * F.cross_entropy(logits, y2, label_smoothing=args.label_smoothing)
            if spk_head is not None and y2 is None:
                prog = step / max(1, total_steps)
                lam_adv = args.adv * (2.0 / (1.0 + math.exp(-10.0 * prog)) - 1.0)
                sp_logits = spk_head(model.last_hidden_rate, lam_adv)
                loss = loss + args.adv_weight * F.cross_entropy(sp_logits, s_tr[idx])
            if teachers:
                with torch.no_grad():
                    # averaged teacher class probabilities, tempered: p^(1/T) renormalised
                    tp = torch.stack([F.softmax(torch.log(to_probs(t(xb), t).clamp_min(1e-12)) / tt, dim=1)
                                      for t, tt in zip(teachers, t_temps)]).mean(0)
                    pt = F.softmax(torch.log(tp.clamp_min(1e-8)) / args.kd_temp, dim=1)
                kd = F.kl_div(F.log_softmax(logits / args.kd_temp, dim=1), pt, reduction="batchmean") * args.kd_temp ** 2
                loss = (1 - args.kd_weight) * loss + args.kd_weight * kd
            opt.zero_grad(set_to_none=True)
            if not bool(torch.isfinite(loss)):
                step += 1
                continue
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            model.clamp_()
            step += 1
            with torch.no_grad():
                if ep >= args.warmup and args.ema > 0:
                    if not ema_on:
                        ema_model.load_state_dict(model.state_dict())
                        ema_on = True
                    else:
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.lerp_(pm, 1 - args.ema)
                        for be, bm in zip(ema_model.buffers(), model.buffers()):
                            if be.dtype.is_floating_point:
                                be.lerp_(bm, 1 - args.ema)  # BN statistics follow the averaged weights
                            else:
                                be.copy_(bm)
            tl += float(loss.detach()) * len(yb)
            tc += float((out.argmax(1) == yb).sum())
        ema_model.set_sigma(model_sigma(model))
        h = {"epoch": ep + 1, "train_loss": round(tl / n_tr, 4), "train_acc": round(tc / n_tr, 4),
             "sigma": round(model_sigma(model), 3), "rate": round(float(model.last_rate), 4),
             "seconds": round(time.time() - t_ep, 2)}
        do_eval = x_va is not None and (ep + 1 >= select_from or (ep + 1) % 5 == 0)
        if do_eval:
            for key, m in (("raw", model), ("ema", ema_model if ema_on else None)):
                if m is None:
                    continue
                m.set_hard(args.eval_hard)
                sc = score(predict(m, x_va, "none"), y_va)
                m.set_hard(False)
                h[f"{key}_val_acc"] = round(sc["acc"], 4)
                h[f"{key}_val_nll"] = round(sc["nll"], 4)
                if ep + 1 >= select_from:
                    ba, bl, _, _ = best[key]
                    if sc["acc"] > ba or (sc["acc"] == ba and sc["nll"] < bl):
                        best[key] = (sc["acc"], sc["nll"], ep + 1, copy.deepcopy(m.state_dict()))
            h["eval_seconds"] = round(time.time() - t_ep - h["seconds"], 2)
        record["history"].append(h)
        msg = f"ep {ep+1:3d} | loss {h['train_loss']:.3f} tr {h['train_acc']*100:5.1f} | sig {h['sigma']:.2f} | rate {h['rate']:.3f}"
        if "raw_val_acc" in h:
            msg += f" | val {h['raw_val_acc']*100:5.2f} ema {h.get('ema_val_acc', 0)*100:5.2f}"
            msg += f" | best raw {best['raw'][0]*100:5.2f}@{best['raw'][2]} ema {best['ema'][0]*100:5.2f}@{best['ema'][2]}"
        print(msg + f" | {h['seconds']}s", flush=True)
        if (ep + 1) % 10 == 0:
            write_json(out_json, record)

    final_sigma = model_sigma(model)
    if args.select_final and not args.full_train:
        choice = "raw"
        state = copy.deepcopy(model.state_dict())
        record["selected"] = {"weights": "raw", "epoch": args.epochs, "rule": "final epoch (fixed beforehand)"}
    elif args.full_train:
        choice = args.final_weights if ema_on else "raw"
        state = copy.deepcopy((ema_model if choice == "ema" else model).state_dict())
        record["selected"] = {"weights": choice, "epoch": args.epochs, "rule": "final epoch (fixed beforehand)"}
    else:
        choice = "ema" if (best["ema"][0], -best["ema"][1]) > (best["raw"][0], -best["raw"][1]) else "raw"
        acc, nll, ep_sel, state = best[choice]
        record["selected"] = {"weights": choice, "epoch": ep_sel, "val_acc": round(acc, 4), "val_nll": round(nll, 4),
                              "raw_best": {"val_acc": round(best["raw"][0], 4), "epoch": best["raw"][2]},
                              "ema_best": {"val_acc": round(best["ema"][0], 4), "epoch": best["ema"][2]},
                              "rule": f"best validation accuracy over epochs >= {select_from}, raw or EMA"}
    final = build_model(cfg_dict).to(dev)
    final.load_state_dict(state)
    final.set_sigma(final_sigma)
    final.set_hard(args.eval_hard)
    if args.ckpt_dir is not None:
        d = Path(args.ckpt_dir) / args.tag
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state": state, "cfg": cfg_dict, "sigma": final_sigma, "hard": args.eval_hard,
                    "choice": choice}, d / f"seed_{args.seed}.pt")
    tag_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    if x_va is not None:
        pv = predict(final, x_va, args.tta)
        record["val_final_policy"] = {**{k: round(v, 4) for k, v in score(pv, y_va).items()}, "tta": args.tta,
                                      "eval_hard": args.eval_hard}
        arrays["val_probs"] = pv.cpu().numpy().astype(np.float32)
        arrays["val_y"] = y_va.cpu().numpy()
        if args.screen_policies:
            scr = {}
            for hard in (False, True):
                final.set_hard(hard)
                for pol in ("none", "warp3", "warp5", "shift3", "warpshift5"):
                    scr[f"{'hard' if hard else 'soft'}_{pol}"] = round(score(predict(final, x_va, pol), y_va)["acc"], 4)
            final.set_hard(args.eval_hard)
            record["val_policy_screen"] = scr
            print(f"[screen] {scr}", flush=True)
    if not args.no_test:
        x_te = prep(test.x)
        y_te = test.y.to(dev)
        pt = predict(final, x_te, args.tta)
        sc = score(pt, y_te)
        record["test"] = {"evaluated_once": True, "acc": round(sc["acc"], 4), "nll": round(sc["nll"], 4),
                          "tta": args.tta, "eval_hard": args.eval_hard, "weights": choice}
        arrays["test_probs"] = pt.cpu().numpy().astype(np.float32)
        arrays["test_y"] = y_te.cpu().numpy()
        print(f"[test] {choice}@{record['selected']['epoch']} tta={args.tta} acc {sc['acc']*100:.2f}", flush=True)
    else:
        record["test"] = {"evaluated_once": False}
    if arrays:
        np.savez_compressed(tag_dir / f"seed_{args.seed}_probs.npz", **arrays)
    record["status"] = "done"
    record["date_finished"] = now_iso()
    record["wall_seconds"] = round(time.time() - t0, 1)
    write_json(out_json, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
