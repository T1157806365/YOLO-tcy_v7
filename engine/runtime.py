from __future__ import annotations

import contextlib
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> Dict:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise TypeError(f"Config must be a dict, got {type(cfg)}")
    return cfg


def set_seed(seed: int = 0, deterministic: bool = True):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        if os.environ.get("V7_STRICT_REPRO") == "1":
            if torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
                raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cuda.matmul.allow_tf32 = False
            print("[V7 STRICT] deterministic_algorithms=True warn_only=False", flush=True)
        else:
            torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def parse_device_ids(device) -> List[int]:
    """Parse 3, '3', '3,4,5', [3,4,5]. CPU/-1 returns []."""
    if device is None:
        return [0]

    if isinstance(device, int):
        return [] if device < 0 else [int(device)]

    if isinstance(device, (list, tuple)):
        out = []
        for item in device:
            out.extend(parse_device_ids(item))
        seen = set()
        result = []
        for x in out:
            if x not in seen:
                seen.add(x)
                result.append(x)
        return result

    text = str(device).strip().lower()
    if text in {"cpu", "-1", "none"}:
        return []
    if text.startswith("cuda:"):
        text = text[len("cuda:") :]
    text = text.replace(";", ",")

    ids = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx >= 0:
            ids.append(idx)

    seen = set()
    result = []
    for idx in ids:
        if idx not in seen:
            seen.add(idx)
            result.append(idx)
    return result


def select_device(device: str | int | Iterable[int] = "0") -> torch.device:
    ids = parse_device_ids(device)
    if not ids:
        return torch.device("cpu")

    if not torch.cuda.is_available():
        print("[device] CUDA unavailable; falling back to CPU")
        return torch.device("cpu")

    index = int(ids[0])
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(
            f"Invalid CUDA device {index}; available=0..{torch.cuda.device_count() - 1}"
        )

    torch.cuda.set_device(index)
    return torch.device(f"cuda:{index}")


def autocast_context(device: torch.device, enabled: bool = True):
    enabled = bool(enabled and device.type == "cuda")
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=True,
    )


def preprocess_batch(batch: Dict, device: torch.device) -> Dict:
    for key in ("rgb_img", "rgb_semantic_img", "tir_img"):
        if key not in batch:
            raise KeyError(f"batch missing image key: {key}")
        batch[key] = batch[key].to(device, non_blocking=True).float().div_(255.0)

    tensor_keys = (
        "rgb_cls",
        "rgb_bboxes",
        "rgb_semantic_bboxes",
        "rgb_batch_idx",
        "tir_cls",
        "tir_bboxes",
        "tir_batch_idx",
    )

    for key in tensor_keys:
        if key in batch:
            batch[key] = batch[key].to(device, non_blocking=True)

    return batch


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
