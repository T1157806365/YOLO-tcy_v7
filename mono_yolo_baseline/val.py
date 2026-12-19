from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path

from .common import (
    add_shared,
    apply_shared,
    batch_size,
    config,
    data_path,
    devices,
    dump_json,
    load_yaml,
    require_file,
    resolve,
    safe_name,
    show,
    size,
)


def main():
    p = argparse.ArgumentParser(
        description="Validate or test a single-modality YOLO checkpoint"
    )
    add_shared(p)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val", "test"])
    a = p.parse_args()
    root = Path(a.root).expanduser().resolve()
    c = apply_shared(config(a.cfg), a, "eval")
    v = c["eval"]
    ck = require_file(resolve(root, a.weights))
    if ck.suffix.lower() != ".pt":
        p.error("--weights must point to a .pt file")
    # Native run arguments are saved next to weights/; use them to avoid accidental
    # cross-dataset or cross-resolution tests unless explicitly overridden.
    args_file = ck.parent.parent / "args.yaml"
    prior = load_yaml(args_file) if args_file.is_file() else {}
    if (
        not any((a.dataset, a.modality, a.data))
        and not c["data"].get("yaml")
        and prior.get("data")
    ):
        c["data"]["yaml"] = prior["data"]
    dpath, d = data_path(c["data"], root)
    if a.imgsz is None and "imgsz" not in v:
        v["imgsz"] = prior.get("imgsz", c["train"]["imgsz"])
    size(v["imgsz"])
    v["split"] = a.split or v["split"]
    if not d.get(v["split"]):
        raise ValueError(f"Dataset has no '{v['split']}' split: {dpath}")
    device, n = devices(v["device"])
    if n != 1:
        p.error(
            "Standalone validation uses one GPU (or cpu); multi-GPU is supported for training"
        )
    v["device"] = device
    batch_size(v["batch"], n)
    project = resolve(root, c["output"]["project"]).parent / "evaluation"
    prefix = a.name or f"{ck.parent.parent.name}_{ck.stem}"
    if not a.name:
        import re

        prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).lstrip("._-") or "model"
    name = safe_name(
        f"{prefix}_{v['split']}_{v['imgsz']}_{dt.datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    opts = dict(v, data=str(dpath), project=str(project), name=name, exist_ok=False)
    show({"weights": str(ck), "eval_args": opts, "output": str(project / name)})
    if a.dry_run:
        return
    from ultralytics import YOLO, __version__

    os.chdir(root)
    yolo = YOLO(str(ck), task="detect")
    metrics = yolo.val(**opts)
    b = metrics.box
    speed = dict(getattr(metrics, "speed", {}) or {})
    inference = float(speed.get("inference", 0) or 0)
    stats = {
        "weights": str(ck),
        "data": str(dpath),
        "split": v["split"],
        "imgsz": v["imgsz"],
        "batch": v["batch"],
        "device": v["device"],
        "ultralytics": __version__,
        "P_pct": 100 * float(b.mp),
        "R_pct": 100 * float(b.mr),
        "AP50_pct": 100 * float(b.map50),
        "AP75_pct": 100 * float(b.map75),
        "AP5095_pct": 100 * float(b.map),
        "params_M": sum(x.numel() for x in yolo.model.parameters()) / 1e6,
        "speed_ms_per_image": speed,
        "FLOPs_G": calculate_flops(ck, v["imgsz"]),
        "inference_only_FPS_estimate": 1000 / inference if inference > 0 else None,
    }
    actual = Path(getattr(metrics, "save_dir", None) or project / name).resolve()
    dump_json(actual / "baseline_metrics.json", stats)
    show(stats)
    print(f"[SAVED] {actual}", flush=True)


def calculate_flops(weights, imgsz):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    net = YOLO(str(weights)).model.float().cpu().eval()
    net.fuse(verbose=False)

    value = float(get_flops(net, imgsz=imgsz))
    return value if value > 0 else None


if __name__ == "__main__":
    main()
