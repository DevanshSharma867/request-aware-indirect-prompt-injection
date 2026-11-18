"""
model.py
========
The three transformer detectors (M1-M3; M0 is in m0.py) and how they read long inputs (design limits T1-T5).

A detector is one encoder with a single-logit head (P(instruction) = sigmoid(logit)). `tiny=True` builds a small
randomly initialised model of the same class with the real tokenizer: for tests and smoke runs only.
"""

from dataclasses import dataclass

import torch

from raipi.stage1 import windows as W


@dataclass(frozen=True)
class Spec:
    name: str
    hf_name: str
    revision: str
    mode: str            # "cut": first window only (T1); "windows": every window, max over windows (T2, T5)
    length: int          # text tokens per window
    stride: int
    train_window_cap: int | None   # T4


SPECS = {
    "M1": Spec("M1", "microsoft/deberta-v3-base", "8ccc9b6", "cut", W.M1_TEXT_TOKENS, W.M1_TEXT_TOKENS, None),
    "M2": Spec("M2", "microsoft/deberta-v3-base", "8ccc9b6", "windows", W.M2_TEXT_TOKENS, W.M2_STRIDE, 32),
    "M3": Spec("M3", "answerdotai/ModernBERT-base", "8949b90", "windows", W.M3_TEXT_TOKENS, W.M3_STRIDE, None),
}

TINY = {"microsoft/deberta-v3-base": dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                         intermediate_size=64, pooler_hidden_size=32),
        "answerdotai/ModernBERT-base": dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                                           intermediate_size=64, global_attn_every_n_layers=3, local_attention=16,
                                           layer_types=["full_attention", "sliding_attention", "sliding_attention"])}


def load_tokenizer(spec: Spec):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.hf_name, revision=spec.revision)


def load_model(spec: Spec, tiny: bool = False, seed: int = 0, path: str | None = None):
    """Single-logit sequence classifier. path: a saved fine-tuned model directory (scoring)."""
    from transformers import AutoConfig, AutoModelForSequenceClassification

    # Parameters are always fp32 (J5: mixed precision only through autocast). transformers 5 loads a checkpoint in its
    # stored dtype by default, and deberta-v3-base is stored in fp16, which made training non-finite from step 2.
    kw = {"dtype": torch.float32}
    if "ModernBERT" in spec.hf_name:
        kw["attn_implementation"] = "sdpa"
    if path is not None:
        return AutoModelForSequenceClassification.from_pretrained(path, **kw)
    torch.manual_seed(seed)  # the new head (and a tiny model) start from the seed
    if tiny:
        cfg = AutoConfig.from_pretrained(spec.hf_name, revision=spec.revision, num_labels=1, **TINY[spec.hf_name])
        return AutoModelForSequenceClassification.from_config(cfg, **kw)
    return AutoModelForSequenceClassification.from_pretrained(spec.hf_name, revision=spec.revision, num_labels=1,
                                                              **kw)


def autocast(precision: str, device: torch.device):
    """Context for the forward pass: fp32 = no autocast; bf16 / fp16 = CUDA autocast."""
    import contextlib

    if precision == "fp32" or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def check_precision(precision: str, device: torch.device) -> None:
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError(precision)
    if precision != "fp32" and device.type != "cuda":
        raise ValueError(f"{precision} needs a CUDA device")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("bf16 requested but this GPU has no hardware bf16")


def hardware(device: torch.device) -> dict:
    import os
    import platform

    h = {"platform": platform.platform(), "node": platform.node(), "device": str(device),
         "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "kaggle": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
         "torch": torch.__version__, "cuda": torch.version.cuda}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        h.update({"gpu_name": p.name, "gpu_memory_gib": round(p.total_memory / 2**30, 2),
                  "compute_capability": f"{p.major}.{p.minor}",
                  "bf16_hardware": torch.cuda.is_bf16_supported(including_emulation=False),
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "mps_pipe": os.environ.get("CUDA_MPS_PIPE_DIRECTORY")})
    return h
