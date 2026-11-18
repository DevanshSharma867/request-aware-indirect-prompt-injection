"""
stage1_timing.py
================
Measures, on the GPU it runs on, training and scoring throughput (tokens per second) of M1, M2 and M3 with the real
pretrained weights and the real training step, plus peak GPU memory. Nothing is saved but the timing record; the
checkpoints it writes go to a temporary folder and are deleted.

  training   `--train-steps` optimizer steps on a seeded sample of v4 train rows (same sampler, windows and loss as a
             real run); tokens = model tokens in the forward passes with gradients
  scoring    a seeded sample of rows from enron_clean_extra and TB-Matched (long-tailed lengths), every window
  Speed and memory only: no score is kept and no metric is computed on any set. Health counters only (finite
  losses, gradient norms and scores).
  M3 memory  one training step on a single full 8,192-token window in fp32; if it runs out of memory, again with
             fp16 autocast and gradient scaling (the Kaggle T4 rule, decisions o); measured once with the whole
             card and once capped at a T4-sized budget (--t4-budget-gib, default 14.5 GiB)

    .venv/bin/python scripts/stage1_timing.py --precision fp32            # T4 (Kaggle)
    .venv/bin/python scripts/stage1_timing.py --precision bf16            # cluster GPU, if it has hardware bf16
Writes results/timing/<gpu name>_<precision>_<time>.json.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from raipi.stage1 import data as D  # noqa: E402
from raipi.stage1.encode import encode_rows  # noqa: E402
from raipi.stage1.model import SPECS, autocast, check_precision, hardware, load_model, load_tokenizer  # noqa: E402
from raipi.stage1.score import score_rows  # noqa: E402
from raipi.stage1.train import TrainConfig, train  # noqa: E402

BUDGET = {"M1": 8192, "M2": 8192, "M3": 16384}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def peak(device):
    return round(torch.cuda.max_memory_allocated() / 2**30, 3) if device.type == "cuda" else None


def m3_memory(device, tok, spec, precision, budget_gib=None):
    """One train step on one 8,192-token window; returns {precision: peak GiB or 'oom'}. budget_gib caps the memory
    this process may allocate (torch.cuda.set_per_process_memory_fraction), to emulate a smaller card."""
    out = {"budget_gib": budget_gib}
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    idx = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget_gib / total) if budget_gib else 1.0, idx)
    tries = [precision] if precision != "fp32" else ["fp32", "fp16"]
    for prec in tries:
        model = load_model(spec, seed=0).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        scaler = torch.amp.GradScaler("cuda") if prec == "fp16" else None
        ids = torch.randint(5, tok.vocab_size - 1, (1, spec.length + 2), device=device)
        torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        try:
            t = time.time()
            with autocast(prec, device):
                loss = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().sum()
            (scaler.scale(loss) if scaler else loss).backward()
            (scaler.step(opt), scaler.update()) if scaler else opt.step()
            sync(device)
            out[prec] = {"peak_gib": peak(device), "seconds": round(time.time() - t, 3)}
        except torch.cuda.OutOfMemoryError:
            out[prec] = "oom"
        del model, opt
        torch.cuda.empty_cache() if device.type == "cuda" else None
        if out[prec] != "oom":
            break
    torch.cuda.set_per_process_memory_fraction(1.0, idx)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--models", default="M1,M2,M3")
    ap.add_argument("--train-rows", type=int, default=640)
    ap.add_argument("--train-steps", type=int, default=15)
    ap.add_argument("--score-rows", type=int, default=400)
    ap.add_argument("--t4-budget-gib", type=float, default=14.5, help="usable memory of a 16 GB T4")
    ap.add_argument("--tiny", action="store_true", help="tiny random models: checks the script runs (CPU)")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check_precision(a.precision, device)
    rec = {"hardware": hardware(device), "precision": a.precision, "args": vars(a), "models": {}}
    tr = D.sample(D.load_set("train"), a.train_rows, 0)
    sc = {s: D.sample(D.load_set(s), a.score_rows // 2, 0) for s in ("enron_clean_extra", "TB-Matched")}
    for m in a.models.split(","):
        spec = SPECS[m]
        tok = load_tokenizer(spec)
        r = {}
        rows = encode_rows(tr, tok, spec, train=True)
        tmp = Path(tempfile.mkdtemp())
        prec = a.precision
        if m == "M3" and device.type != "cuda":
            r["m3_memory_8192"] = "skipped (no CUDA)"
        elif m == "M3":
            r["m3_memory_8192"] = m3_memory(device, tok, spec, a.precision)
            r["m3_memory_8192_t4_budget"] = m3_memory(device, tok, spec, a.precision, a.t4_budget_gib)
            if a.precision == "fp32" and r["m3_memory_8192"].get("fp32") == "oom":  # does not fit even here
                prec = "fp16"
        cfg = TrainConfig(model=m, seed=0, token_budget=BUDGET[m], precision=prec, max_steps=a.train_steps,
                          ckpt_every=10**9)
        model = load_model(spec, tiny=a.tiny, seed=0)
        probe = encode_rows(next(iter(sc.values())), tok, spec)
        r["health_before_training"] = {"nonfinite_scores": int((~np.isfinite(
            score_rows(model.to(device), probe, spec, tok, BUDGET[m], prec, device).score)).sum()), "rows": len(probe)}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        train(cfg, rows, [], [], tok, model, tmp / "ckpt", tmp / "log.jsonl", device, log=lambda *_: None)
        sync(device)
        secs = time.time() - t
        log = [json.loads(x) for x in (tmp / "log.jsonl").read_text().splitlines()]
        steady = log[1:]  # the first step includes CUDA warm-up
        ntok = sum(x["n_tokens"] for x in steady)
        dt = log[-1]["seconds"] - log[0]["seconds"]
        r["health_training"] = {"steps": len(log), "nonfinite_losses": sum(not np.isfinite(x["loss"]) for x in log),
                                "nonfinite_grad_norms": sum(not np.isfinite(x["grad_norm"]) for x in log),
                                "first_nonfinite_step": next((x["global_step"] for x in log
                                                              if not np.isfinite(x["loss"] + x["grad_norm"])), None),
                                "params_finite": bool(all(torch.isfinite(q).all() for q in model.parameters()))}
        r["train"] = {"precision": prec, "steps_timed": len(steady), "rows": sum(x["n_rows"] for x in steady),
                      "tokens": ntok, "seconds": round(dt, 2), "tokens_per_second": round(ntok / dt, 1),
                      "seconds_per_step": round(dt / len(steady), 3), "wall_seconds_incl_load_and_save":
                      round(secs, 2), "peak_gib": peak(device), "token_budget": BUDGET[m]}
        model.eval()
        r["score"] = {}
        for s, d in sc.items():
            enc = encode_rows(d, tok, spec)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = time.time()
            out = score_rows(model, enc, spec, tok, BUDGET[m], prec, device)
            sync(device)
            secs = time.time() - t
            ntok = int((out.n_text_tokens.clip(upper=spec.length) if spec.mode == "cut" else
                        out.n_text_tokens).sum() + 2 * out.n_windows.sum())
            r["score"][s] = {"nonfinite_scores": int((~np.isfinite(out.score)).sum()), "rows": len(d), "windows": int(out.n_windows.sum()), "tokens": ntok,
                             "seconds": round(secs, 2), "tokens_per_second": round(ntok / secs, 1),
                             "peak_gib": peak(device)}
        rec["models"][m] = r
        print(m, json.dumps(r), flush=True)
        del model
        shutil.rmtree(tmp, ignore_errors=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out = ROOT / "results" / "timing"
    out.mkdir(parents=True, exist_ok=True)
    gpu = rec["hardware"].get("gpu_name", "cpu").replace(" ", "_")
    p = out / f"{gpu}_{a.precision}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(rec, indent=1) + "\n")
    print("written", p)


if __name__ == "__main__":
    np.seterr(over="ignore")
    main()
