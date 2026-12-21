"""Clean-protocol trainer for the in-house small SHD model family.

Protocol (docs/CLEAN_PROTOCOL.md):
* validation = whole held-out training speakers (default) carved from the
  official train file; the test file is never read during training;
* checkpoint selection = best validation accuracy among the epochs whose
  model is the deployable form (delays hardened, integer mode if --qat);
* test is evaluated exactly once, on the selected checkpoint, at the end,
  unless --no-test is given (used for every hyperparameter screen).

Example:
    python experiments/shd_clean/train.py --data-dir <SHD_DIR> \
        --cache-dir <CACHE_DIR> --hidden 128 --epochs 150 --seed 1 \
        --tag adapt_delay_rec --out results/shd_clean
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, environment, git_state, now_iso, sanitized_command, write_json  # noqa: E402
from data import augment, file_md5, load_split, make_split  # noqa: E402
from models import NetConfig, ShdNet, SpikeFn  # noqa: E402
import intsim  # noqa: E402


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--dt-ms", type=float, default=10.0)
    p.add_argument("--t-max-ms", type=float, default=1000.0)
    p.add_argument("--pool", type=int, default=5)
    p.add_argument("--binary-input", action="store_true", help="clip binned counts to {0,1} (one input event per active (step, channel))")
    p.add_argument("--split", default="speaker", choices=["speaker", "fold", "random", "all"],
                   help="'all': train on every training speaker, no validation (needs --select-epoch)")
    p.add_argument("--val-fold", type=int, default=0, help="--split fold: which speaker fold is validation")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=20261201)
    # model
    p.add_argument("--hidden", type=str, default="128", help="comma list, e.g. 128 or 128,128")
    p.add_argument("--neuron", default="adapt", choices=["rtl", "shift", "adapt"])
    p.add_argument("--no-rec", dest="recurrent", action="store_false")
    p.add_argument("--no-delays", dest="delays", action="store_false")
    p.add_argument("--max-delay", type=int, default=25)
    p.add_argument("--no-hsi", dest="hsi", action="store_false")
    p.add_argument("--reset", default="hard", choices=["hard", "soft"])
    p.add_argument("--w-bits", type=int, default=8)
    p.add_argument("--state-bits", type=int, default=16, choices=range(12, 19),
                   help="wrap width of the integer state and currents (PE: 16; <= 18 keeps float32 exact)")
    p.add_argument("--readout-shift", type=float, default=4.0)
    p.add_argument("--sum-start", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--surrogate-slope", type=float, default=5.0)
    # training
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr-pos", type=float, default=5e-2)
    p.add_argument("--lr-ab", type=float, default=5e-2)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--anneal-end", type=float, default=0.6, help="fraction of epochs at which delay sigma reaches its floor")
    p.add_argument("--sigma-min", type=float, default=0.3)
    p.add_argument("--qat", action="store_true", help="switch to exact integer mode for the final phase")
    p.add_argument("--qat-start", type=float, default=0.7, help="fraction of epochs at which integer mode starts")
    p.add_argument("--rate-target", type=float, default=0.0, help="hinge on hidden rate above this (0 = off)")
    p.add_argument("--rate-lambda", type=float, default=0.0)
    p.add_argument("--readout-loss", default="sum", choices=["sum", "softmax_sum"],
                   help="training loss on the readout: CE on the time-summed membrane (default) or on the "
                        "time-averaged softmax of the membrane (SE-adLIF style); the deployed integer "
                        "prediction is argmax of the time-summed membrane in both cases")
    p.add_argument("--select-epoch", type=int, default=0,
                   help="0: deploy the best-validation epoch (raw or EMA). E > 0: deploy the weights of epoch E "
                        "(rule fixed beforehand by cross-validation; --select-weights picks raw or EMA)")
    p.add_argument("--select-weights", default="ema", choices=["raw", "ema"])
    p.add_argument("--ema", type=float, default=0.0,
                   help="EMA decay of the weights (0 = off). With EMA, raw and EMA weights are both "
                        "scored on validation every eligible epoch and the higher one is deployed")
    # augmentation
    p.add_argument("--aug-ch-shift", type=int, default=0)
    p.add_argument("--aug-time-stretch", type=float, default=0.0)
    p.add_argument("--aug-drop-ch", type=float, default=0.0)
    p.add_argument("--aug-drop-t", type=float, default=0.0)
    # run
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tag", default="run")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "shd_clean")
    p.add_argument("--ckpt-dir", type=Path, default=None, help="where .pt checkpoints and int exports go (outside the repo)")
    p.add_argument("--no-test", action="store_true", help="screening run: never touch the test file")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-train-batches", type=int, default=0, help="debug: limit batches per epoch")
    p.add_argument("--cuda-graph", action="store_true",
                   help="capture the training step in a CUDA graph (recaptured every epoch; drops the last partial batch)")
    return p.parse_args(argv)


def build_cfg(args: argparse.Namespace, n_in: int) -> NetConfig:
    return NetConfig(
        n_in=n_in, hidden=[int(h) for h in args.hidden.split(",")], neuron=args.neuron,
        recurrent=args.recurrent, delays=args.delays, max_delay=args.max_delay, hsi=args.hsi,
        reset=args.reset, w_bits=args.w_bits, readout_shift=args.readout_shift,
        sum_start=args.sum_start, dropout=args.dropout, readout_loss=args.readout_loss,
        state_bits=args.state_bits,
    )


def lr_factor(epoch: int, epochs: int, warmup: int) -> float:
    if epoch < warmup:
        return (epoch + 1) / warmup
    prog = (epoch - warmup) / max(1, epochs - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog))) * 0.99 + 0.01


def sigma_at(epoch: int, epochs: int, d: int, anneal_end: float, sigma_min: float) -> float:
    end = max(1, int(round(anneal_end * epochs)))
    s0 = d / 2.0
    if epoch >= end:
        return sigma_min
    # geometric decay from D/2 to sigma_min
    return s0 * (sigma_min / s0) ** (epoch / end)


def train_step(model: ShdNet, opt: torch.optim.Optimizer, xb: torch.Tensor, yb: torch.Tensor,
               args: argparse.Namespace, cfg: NetConfig, zero: bool) -> torch.Tensor:
    """One optimisation step without host synchronisation (CUDA-graph safe).
    Returns [loss * batch, correct, spikes] as a float64 tensor."""
    logits, st = model(xb)
    loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
    if args.rate_lambda > 0:
        rate = st["spike_counts"].sum(1) / (xb.shape[1] * sum(cfg.hidden))
        loss = loss + args.rate_lambda * F.relu(rate - args.rate_target).mean()
    if zero:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    if args.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, foreach=True)
    opt.step()
    return torch.stack([loss.detach().double() * xb.shape[0],
                        (st["score"].argmax(1) == yb).sum().double(),
                        st["spike_counts"].detach().sum().double()])


@torch.no_grad()
def evaluate(model: ShdNet, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> Dict[str, object]:
    if len(y) == 0:  # --split all: no validation set
        return {"acc": float("nan"), "loss": float("nan"), "rate": float("nan"), "preds": torch.zeros(0, dtype=torch.long)}
    model.eval()
    correct = 0
    loss = 0.0
    spikes = 0.0
    preds = []
    for i in range(0, len(y), bs):
        xb = x[i:i + bs].float()
        yb = y[i:i + bs]
        logits, st = model(xb)
        loss += float(F.cross_entropy(logits, yb, reduction="sum"))
        p = st["score"].argmax(1)
        preds.append(p.cpu())
        correct += int((p == yb).sum())
        spikes += float(st["spike_counts"].sum())
    n_neurons = sum(model.cfg.hidden)
    return {"acc": correct / len(y), "loss": loss / len(y),
            "rate": spikes / (len(y) * x.shape[1] * n_neurons), "preds": torch.cat(preds)}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.split == "all" and args.select_epoch <= 0:
        raise SystemExit("--split all has no validation set: a fixed --select-epoch is required")
    raw_argv = sys.argv if argv is None else [__file__, *argv]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    SpikeFn.slope = args.surrogate_slope
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.time()
    train = load_split(args.data_dir, "train", args.dt_ms, args.t_max_ms, args.pool, args.cache_dir)
    test_meta = load_split(args.data_dir, "test", args.dt_ms, args.t_max_ms, args.pool, args.cache_dir)
    if args.binary_input:
        train.x.clamp_(max=1)
        test_meta.x.clamp_(max=1)
    split = make_split(train, test_meta, args.split, args.val_fraction, args.split_seed, args.val_fold, args.n_folds)
    tr_idx = torch.from_numpy(split["train_idx"])
    va_idx = torch.from_numpy(split["val_idx"])
    x_tr = train.x[tr_idx].to(dev)
    y_tr = train.y[tr_idx].to(dev)
    x_va = train.x[va_idx].to(dev)
    y_va = train.y[va_idx].to(dev)
    print(f"[data] train {len(y_tr)} val {len(y_va)} (speakers {split['info']['val_speakers']}) "
          f"T={x_tr.shape[1]} C={x_tr.shape[2]} load {time.time()-t0:.1f}s", flush=True)

    cfg = build_cfg(args, x_tr.shape[2])
    model = ShdNet(cfg).to(dev)
    pos_params, ab_params, other = [], [], []
    for n, p_ in model.named_parameters():
        if not p_.requires_grad:
            continue
        if n.endswith(".pos"):
            pos_params.append(p_)
        elif n.endswith(".a") or n.endswith(".b"):
            ab_params.append(p_)
        else:
            other.append(p_)
    groups = [{"params": other, "lr": args.lr, "base": args.lr, "weight_decay": args.wd}]
    if pos_params:
        groups.append({"params": pos_params, "lr": args.lr_pos, "base": args.lr_pos, "weight_decay": 0.0})
    if ab_params:
        groups.append({"params": ab_params, "lr": args.lr_ab, "base": args.lr_ab, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, capturable=bool(args.cuda_graph and dev.type == "cuda"))
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1000)
    params_list = [p_ for p_ in model.parameters()]
    ema_params: Optional[List[torch.Tensor]] = None  # started after the warm-up epochs

    n_par = model.n_params_inference()
    deploy_int = bool(args.qat)
    anneal_end_ep = int(round(args.anneal_end * args.epochs)) if cfg.delays else 0
    qat_start_ep = int(round(args.qat_start * args.epochs)) if deploy_int else args.epochs + 1
    select_from = max(anneal_end_ep, qat_start_ep if deploy_int else 0)
    print(f"[model] params {n_par['total']} weight-mem {model.weight_memory_bits()/8/1024:.1f} KiB | "
          f"select from epoch {select_from+1} | int deploy {deploy_int}", flush=True)

    out_dir = Path(args.out) / args.tag
    out_json = out_dir / f"seed_{args.seed}.json"
    ckpt_dir = Path(args.ckpt_dir) / args.tag if args.ckpt_dir else None
    placeholders = {"<SHD_DIR>": str(args.data_dir), "<CACHE_DIR>": str(args.cache_dir) if args.cache_dir else None,
                    "<CKPT_DIR>": str(args.ckpt_dir) if args.ckpt_dir else None}
    record: Dict[str, object] = {
        "schema": "esfa-shd-clean-v1",
        "status": "running",
        "label": "SIMULATION (PyTorch training on real SHD data)",
        "date_started": now_iso(),
        "command": sanitized_command(raw_argv, placeholders),
        "git": git_state(),
        "environment": environment(),
        "dataset": {"name": "SHD (Cramer et al. 2022)", "train_md5": file_md5(Path(args.data_dir) / "shd_train.h5")
                    if (Path(args.data_dir) / "shd_train.h5").exists() else None,
                    "test_md5": file_md5(Path(args.data_dir) / "shd_test.h5")
                    if (Path(args.data_dir) / "shd_test.h5").exists() else None,
                    "dt_ms": args.dt_ms, "t_max_ms": args.t_max_ms, "channel_pool": args.pool},
        "split": split["info"],
        "seed": args.seed,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                 if k not in ("data_dir", "cache_dir", "ckpt_dir", "out")},
        "model_config": cfg.to_dict(),
        "params_inference": n_par,
        "weight_memory_kib": round(model.weight_memory_bits() / 8 / 1024, 2),
        "selection": {"metric": (f"fixed rule: {args.select_weights} weights at epoch {args.select_epoch}"
                                 if args.select_epoch > 0 else
                                 "val_acc (tie: lower val_loss)" + ("; raw and EMA weights both scored, higher deployed"
                                                                    if args.ema > 0 else "")),
                      "eligible_from_epoch": select_from + 1},
        "history": [],
    }
    for k in ("data_dir", "cache_dir", "ckpt_dir"):
        record["args"][k] = f"<{k.upper()}>"

    best = {"acc": -1.0, "loss": 1e9, "epoch": -1, "state": None, "weights": "raw"}
    n_tr = len(y_tr)
    for ep in range(args.epochs):
        f = lr_factor(ep, args.epochs, args.warmup)
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        if cfg.delays:
            model.set_sigma(sigma_at(ep, args.epochs, cfg.max_delay, args.anneal_end, args.sigma_min))
            for m in model.delay_modules():
                m.hard = ep >= anneal_end_ep
        if deploy_int and ep == qat_start_ep:
            model.set_int_mode(True)
        model.train()
        perm = torch.randperm(n_tr, device=dev, generator=gen)
        t_ep = time.time()
        acc_t = torch.zeros(3, device=dev, dtype=torch.float64)  # loss sum, correct, spikes
        nb = 0
        use_graph = args.cuda_graph and dev.type == "cuda"
        n_full = n_tr // args.batch_size if use_graph else math.ceil(n_tr / args.batch_size)
        graph = None
        for bnum in range(n_full):
            bi = bnum * args.batch_size
            idx = perm[bi:bi + args.batch_size]
            xb = augment(x_tr[idx].float(), gen, args.aug_ch_shift, args.aug_time_stretch,
                         args.aug_drop_ch, args.aug_drop_t)
            yb = y_tr[idx]
            if use_graph and bnum >= 3:
                if graph is None:
                    torch.cuda.synchronize()
                    static_x = xb.clone()
                    static_y = yb.clone()
                    opt.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        static_out = train_step(model, opt, static_x, static_y, args, cfg, zero=False)
                static_x.copy_(xb)
                static_y.copy_(yb)
                graph.replay()
                acc_t += static_out
            else:
                if use_graph:
                    # eager warm-up steps on a side stream before capture
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        acc_t += train_step(model, opt, xb, yb, args, cfg, zero=True)
                    torch.cuda.current_stream().wait_stream(s)
                else:
                    acc_t += train_step(model, opt, xb, yb, args, cfg, zero=True)
            nb += 1
            if args.ema > 0 and ep >= args.warmup:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [q.detach().clone() for q in params_list]
                    else:
                        torch._foreach_lerp_(ema_params, [q.detach() for q in params_list], 1.0 - args.ema)
            if args.max_train_batches and nb >= args.max_train_batches:
                break
        del graph
        seen = min(n_tr, nb * args.batch_size)
        tl, tc, sp = (float(v) for v in acc_t.tolist())
        ev = evaluate(model, x_va, y_va)
        ev_e = None
        ema_model = None
        if ema_params is not None:
            ema_model = copy.deepcopy(model)
            with torch.no_grad():
                for q, e in zip(ema_model.parameters(), ema_params):
                    q.copy_(e)
            ev_e = evaluate(ema_model, x_va, y_va)
        dt = time.time() - t_ep
        h = {"epoch": ep + 1, "train_loss": round(tl / seen, 4), "train_acc": round(tc / seen, 4),
             "train_rate": round(sp / (seen * x_tr.shape[1] * sum(cfg.hidden)), 4),
             "val_acc": round(ev["acc"], 4), "val_loss": round(ev["loss"], 4), "val_rate": round(ev["rate"], 4),
             "ema_val_acc": round(ev_e["acc"], 4) if ev_e else None,
             "ema_val_loss": round(ev_e["loss"], 4) if ev_e else None,
             "lr": round(args.lr * f, 6), "int_mode": model.int_mode,
             "sigma": round(float(model.delay_modules()[0].sigma), 3) if cfg.delays else None,
             "seconds": round(dt, 1)}
        record["history"].append(h)
        eligible = ep >= select_from
        for kind, e, mdl in (("raw", ev, model), ("ema", ev_e, ema_model)):
            if not eligible or e is None:
                continue
            if args.select_epoch > 0:
                if ep + 1 == args.select_epoch and kind == args.select_weights:
                    best = {"acc": e["acc"], "loss": e["loss"], "epoch": ep + 1, "weights": kind,
                            "state": {k: v.detach().clone() for k, v in mdl.state_dict().items()}}
                continue
            if e["acc"] > best["acc"] or (e["acc"] == best["acc"] and e["loss"] < best["loss"]):
                best = {"acc": e["acc"], "loss": e["loss"], "epoch": ep + 1, "weights": kind,
                        "state": {k: v.detach().clone() for k, v in mdl.state_dict().items()}}
        del ema_model
        print(f"ep {ep+1:3d} | loss {h['train_loss']:.3f} tr {h['train_acc']*100:5.1f} | val {ev['acc']*100:5.2f} "
              f"({ev['loss']:.3f}) ema {(ev_e['acc']*100 if ev_e else 0):5.2f} | rate {ev['rate']:.4f} | int {int(model.int_mode)} | "
              f"best {best['acc']*100:5.2f}@{best['epoch']} | {dt:.1f}s", flush=True)
        if (ep + 1) % 10 == 0:
            write_json(out_json, record)
        if args.select_epoch > 0 and ep + 1 >= args.select_epoch:
            break  # fixed checkpoint rule: nothing after E* is used

    # ------------------------------------------------------------------ final
    assert best["state"] is not None, "no eligible epoch"
    model.load_state_dict(best["state"])
    if deploy_int:
        model.set_int_mode(True)
    record["selected"] = {"epoch": best["epoch"], "val_acc": round(best["acc"], 4), "val_loss": round(best["loss"], 4),
                          "weights": best["weights"]}
    final_val = evaluate(model, x_va, y_va)
    record["selected"]["val_acc_recheck"] = round(final_val["acc"], 4)
    record["selected"]["val_rate"] = round(final_val["rate"], 4)

    export = intsim.export_model(model, {"tag": args.tag, "seed": args.seed, "dt_ms": args.dt_ms,
                                         "pool": args.pool, "t_max_ms": args.t_max_ms})
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state": best["state"], "cfg": cfg.to_dict(), "args": record["args"]},
                   ckpt_dir / f"seed_{args.seed}.pt")
        intsim.save_export(export, ckpt_dir / f"seed_{args.seed}_int.json")

    # integer-exact path on validation: must agree with the torch int-mode forward
    xv_np = x_va.cpu().numpy()
    yv_np = y_va.cpu().numpy()
    int_val = intsim.accuracy(export, xv_np, yv_np) if len(yv_np) else {"acc": None, "note": "no validation set"}
    record["int_exact_val"] = {k: v for k, v in int_val.items()}
    if deploy_int and len(yv_np):
        sc, _ = intsim.run(export, xv_np[:256])
        agree = float((torch.from_numpy(sc.argmax(1)) == final_val["preds"][:256]).float().mean())
        record["int_exact_val"]["agreement_with_torch_int_mode_first256"] = agree

    if not args.no_test:
        test = test_meta
        x_te = test.x.to(dev)
        y_te = test.y.to(dev)
        te = evaluate(model, x_te, y_te)
        int_te = intsim.accuracy(export, test.x.numpy(), test.y.numpy())
        sops = intsim.synaptic_ops(export, test.x.numpy()[:512])
        record["test"] = {
            "evaluated_once": True,
            "mode": "int" if deploy_int else "float",
            "acc": round(te["acc"], 4), "loss": round(te["loss"], 4), "rate": round(te["rate"], 4),
            "int_exact_acc": round(int_te["acc"], 4),
            "int_exact_overflow_events": int_te["overflow_events"],
            "int_exact_hidden_rate": round(int_te["hidden_rate"], 4),
            "sops_per_sample_first512": {k: round(v, 1) for k, v in sops.items()},
        }
        print(f"[test] {record['test']['mode']} acc {te['acc']*100:.2f} | int-exact {int_te['acc']*100:.2f} "
              f"| sel ep {best['epoch']} val {best['acc']*100:.2f}", flush=True)
    else:
        record["test"] = {"evaluated_once": False, "note": "screening run, test file not used"}
    record["status"] = "done"
    record["date_finished"] = now_iso()
    record["wall_seconds"] = round(time.time() - t0, 1)
    write_json(out_json, record)
    print(f"written {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
