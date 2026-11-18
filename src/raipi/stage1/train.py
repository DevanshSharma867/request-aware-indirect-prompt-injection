"""
train.py
========
Fine-tuning loop of M1-M3 with fixed hyperparameters (no search): AdamW (lr 2e-5, weight decay 0.01 on all weights
except biases and normalisation weights, betas 0.9/0.999, eps 1e-8), linear warmup over the first 10% of optimizer
steps then linear decay to 0, gradient clipping at norm 1.0, 2 epochs, 32 rows per optimizer step. The last
checkpoint is the model; validation AUROC is logged at each epoch end and selects nothing (T7).

Loss of one step = mean over its rows of the row loss:
  * row with window labels: mean binary cross-entropy over its labelled windows (label -1 windows are left out);
  * bag (label-1 row with several windows and no span, T3c): binary cross-entropy of the max window logit against 1.
    The max window is found in eval mode without gradients, then that window is run again in train mode (the
    gradient of a max is the gradient of its argmax).
Batches are length-bucketed: per epoch a seeded shuffle of the rows is cut into chunks of 50 steps, each chunk is
sorted by length and cut into steps of 32 rows, and the steps are shuffled. Within a step, windows are packed into
micro-batches of at most `token_budget` padded tokens (dynamic padding); this changes memory use, not the loss.

Resumable: the full state (model, optimizer, scheduler, grad scaler, RNG, position) is saved atomically every
`ckpt_every` optimizer steps and at each epoch end; a restarted run continues from it and reproduces the
uninterrupted run (tested on CPU).
"""

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from raipi import v4data as V
from raipi.metrics import auroc
from raipi.stage1.encode import capped_windows, window_ids
from raipi.stage1.model import SPECS, autocast, check_precision
from raipi.stage1.score import collate, pack, score_rows, window_logits


@dataclass
class TrainConfig:
    model: str
    seed: int
    epochs: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    clip: float = 1.0
    batch_rows: int = 32
    chunk_steps: int = 50
    token_budget: int = 16384
    precision: str = "fp32"
    ckpt_every: int = 500
    max_hours: float | None = None     # stop cleanly (state saved) after this much wall time: Kaggle sessions
    max_steps: int | None = None       # smoke tests only


def plan_epoch(lengths, seed: int, epoch: int, batch_rows: int, chunk_steps: int) -> list:
    r = V.rng(seed, "batches", epoch)
    order = r.permutation(len(lengths))
    steps = []
    chunk = batch_rows * chunk_steps
    for c in range(0, len(order), chunk):
        part = order[c:c + chunk]
        part = part[np.argsort(-np.asarray(lengths)[part], kind="stable")]
        steps.extend(part[i:i + batch_rows].tolist() for i in range(0, len(part), batch_rows))
    return [steps[i] for i in r.permutation(len(steps))]


def _param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if n.endswith("bias") or "norm" in n.lower() else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(cfg: TrainConfig, rows: list, val_rows: list, val_labels, tok, model, ckpt_dir: Path, log_path: Path,
          device=torch.device("cpu"), log=print) -> dict:
    """rows/val_rows: encode.Row objects (train=True for rows). Returns {"status": "done"|"incomplete", ...}."""
    spec = SPECS[cfg.model]
    check_precision(cfg.precision, device)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_path, final_dir = ckpt_dir / "state.pt", ckpt_dir / "final"
    if (ckpt_dir / "DONE").exists():
        return {"status": "done", "resumed": False, "note": "already finished"}
    model.to(device)
    lengths = [min(r.n_tokens, spec.length) if spec.mode == "cut" else r.n_tokens for r in rows]
    steps_per_epoch = len(plan_epoch(lengths, cfg.seed, 0, cfg.batch_rows, cfg.chunk_steps))
    total = cfg.epochs * steps_per_epoch
    opt = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)
    warm = math.ceil(cfg.warmup_frac * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda") if cfg.precision == "fp16" else None
    gstep, epoch0, step0, resumed = 0, 0, 0, False
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        free = ("max_hours", "max_steps")  # may differ between sessions
        same = lambda c: {k: v for k, v in c.items() if k not in free}  # noqa: E731
        assert same(st["config"]) == same(asdict(cfg)), "config changed since the checkpoint"
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if scaler is not None:
            scaler.load_state_dict(st["scaler"])
        torch.set_rng_state(st["torch_rng"])
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        gstep, epoch0, step0, resumed = st["global_step"], st["epoch"], st["step_in_epoch"], True
        _truncate_log(log_path, gstep)
        log(f"resumed at global step {gstep} (epoch {epoch0}, step {step0})")
    else:
        torch.manual_seed(cfg.seed)
        log_path.write_text("")

    def save(epoch, step_in_epoch):
        _save(state_path, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                           "scaler": scaler.state_dict() if scaler else None, "global_step": gstep, "epoch": epoch,
                           "step_in_epoch": step_in_epoch, "torch_rng": torch.get_rng_state(),
                           "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                           "config": asdict(cfg)})

    t0 = time.time()
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    for epoch in range(epoch0, cfg.epochs):
        plan = plan_epoch(lengths, cfg.seed, epoch, cfg.batch_rows, cfg.chunk_steps)
        for si in range(step0 if epoch == epoch0 else 0, len(plan)):
            idx = plan[si]
            units, bags = [], []
            for i in idx:
                r = rows[i]
                ks = capped_windows(r, spec.train_window_cap, V.rng(cfg.seed, "cap", epoch, i))
                if r.is_bag:
                    bags.append([window_ids(r, k, spec, cls_id, sep_id) for k in ks])
                    continue
                lab = [k for k in ks if r.window_labels[k] != -1]
                for k in lab:
                    units.append((window_ids(r, k, spec, cls_id, sep_id), float(r.window_labels[k]),
                                  1.0 / (len(lab) * len(idx))))
            for cands in bags:
                k = int(np.argmax(window_logits(model, cands, pad_id, cfg.token_budget, cfg.precision, device)))
                units.append((cands[k], 1.0, 1.0 / len(idx)))
            model.train()
            step_loss = 0.0
            for b in pack([len(u[0]) for u in units], cfg.token_budget):
                ids, mask = collate([units[j][0] for j in b], pad_id, device)
                y = torch.tensor([units[j][1] for j in b], device=device)
                w = torch.tensor([units[j][2] for j in b], device=device)
                with autocast(cfg.precision, device):
                    logit = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, reduction="none")
                        * w).sum()
                (scaler.scale(loss) if scaler else loss).backward()
                step_loss += float(loss.detach())
            if scaler:
                scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip))
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            lr = sched.get_last_lr()[0]
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
            with open(log_path, "a") as f:
                f.write(json.dumps({"global_step": gstep, "epoch": epoch, "step": si, "loss": step_loss, "lr": lr,
                                    "grad_norm": gnorm, "n_rows": len(idx), "n_windows": len(units),
                                    "n_tokens": sum(len(u[0]) for u in units),
                                    "seconds": round(time.time() - t0, 3)}) + "\n")
            last = si + 1 == len(plan)
            if gstep % cfg.ckpt_every == 0 and not last:
                save(epoch, si + 1)
            stop = (cfg.max_steps is not None and gstep >= cfg.max_steps) or \
                   (cfg.max_hours is not None and time.time() - t0 > cfg.max_hours * 3600)
            if stop and not last:
                save(epoch, si + 1)
                log(f"stopped at global step {gstep} (state saved)")
                return {"status": "incomplete", "global_step": gstep, "resumed": resumed}
        va = None
        if val_rows:
            sc = score_rows(model, val_rows, spec, tok, cfg.token_budget, cfg.precision, device)  # eval: no RNG
            va = auroc(np.asarray(val_labels, dtype=int), sc.score.to_numpy())
        with open(log_path, "a") as f:
            f.write(json.dumps({"global_step": gstep, "epoch_end": epoch, "val_auroc": va}) + "\n")
        log(f"epoch {epoch} done at global step {gstep}; val AUROC {va} (reported, selects nothing)")
        save(epoch + 1, 0)
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    (ckpt_dir / "DONE").write_text(json.dumps({"global_step": gstep, "steps_per_epoch": steps_per_epoch}) + "\n")
    return {"status": "done", "global_step": gstep, "steps_per_epoch": steps_per_epoch, "resumed": resumed}


def _truncate_log(log_path: Path, gstep: int) -> None:
    if not log_path.exists():
        return
    keep = [ln for ln in log_path.read_text().splitlines() if ln and json.loads(ln)["global_step"] <= gstep]
    log_path.write_text("".join(k + "\n" for k in keep))
