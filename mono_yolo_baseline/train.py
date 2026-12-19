from __future__ import annotations

import argparse
import os
from pathlib import Path

from .common import (
    add_shared,
    apply_shared,
    batch_size,
    config,
    data_path,
    devices,
    model_path,
    require_file,
    resolve,
    run_name,
    save_yaml,
    show,
    size,
)


def plan(args):
    root = Path(args.root).expanduser().resolve()
    c = apply_shared(config(args.cfg), args, "train")
    m, t = c["model"], c["train"]
    if args.model is not None:
        m.update(name=args.model, weights="auto", yaml="auto")
    if args.weights is not None:
        m.update(weights=args.weights, pretrained=True)
    if args.model_yaml is not None:
        m.update(yaml=args.model_yaml, pretrained=False)
    if args.scratch:
        m["pretrained"] = False
    if args.seed is not None:
        t["seed"] = args.seed
    if args.epochs is not None:
        t["epochs"] = args.epochs
    if args.lr0 is not None:
        t["lr0"] = args.lr0
    if args.smoke:
        t.update(epochs=1, fraction=0.02, patience=0)
    size(t["imgsz"])
    device, n = devices(t["device"])
    t["device"] = device
    batch_size(t["batch"], n)
    if t["epochs"] < 1 or t["workers"] < 0:
        raise ValueError("epochs must be positive and workers nonnegative")
    path, dataset = data_path(c["data"], root)
    model = model_path(m, root)
    project = resolve(root, c["output"]["project"])
    name = run_name(c) + ("_smoke" if args.smoke else "")
    out = project / name
    if out.exists():
        raise FileExistsError(
            f"Run exists: {out}; choose a different --name or --resume"
        )
    opts = dict(
        t,
        data=str(path),
        project=str(project),
        name=name,
        exist_ok=False,
        pretrained=bool(m["pretrained"]),
    )
    return c, model, opts, out, n


def main():
    p = argparse.ArgumentParser(
        description="Native single-modality YOLO training (single GPU or DDP)"
    )
    add_shared(p)
    p.add_argument("--model", help="model name, e.g. yolo26s or yolo11m")
    ex = p.add_mutually_exclusive_group()
    ex.add_argument("--weights", help="explicit local pretrained detection .pt")
    ex.add_argument(
        "--model-yaml", help="explicit local model architecture YAML; scratch"
    )
    ex.add_argument(
        "--scratch",
        action="store_true",
        help="train from selected YAML, no pretrained weights",
    )
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--lr0", type=float)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="1 epoch on 2%% of train data, full validation",
    )
    p.add_argument(
        "--resume",
        help="native resume from interrupted run last.pt; only --device may override training config",
    )
    a = p.parse_args()
    if a.resume:
        if (
            any(
                getattr(a, k) is not None
                for k in (
                    "dataset",
                    "modality",
                    "data",
                    "imgsz",
                    "batch",
                    "workers",
                    "name",
                    "model",
                    "weights",
                    "model_yaml",
                    "epochs",
                    "seed",
                    "lr0",
                )
            )
            or a.scratch
            or a.smoke
        ):
            p.error(
                "--resume must use checkpoint settings; only --device, --root, --dry-run are supported"
            )
        ck = require_file(resolve(Path(a.root).resolve(), a.resume))
        if ck.suffix.lower() != ".pt":
            p.error("--resume expects a .pt checkpoint")
        opts = {"resume": True}
        if a.device is not None:
            opts["device"] = devices(a.device)[0]
        show({"resume": str(ck), "options": opts})
        if a.dry_run:
            return
        import torch

        # Trusted local checkpoints only. Guard against native fallback to a new run.
        state = torch.load(str(ck), map_location="cpu", weights_only=False)
        if (
            not isinstance(state, dict)
            or state.get("epoch", -1) < 0
            or state.get("optimizer") is None
        ):
            raise ValueError(
                "Checkpoint has no resumable optimizer/epoch state; use --weights for a new run"
            )
        del state
        from ultralytics import YOLO

        os.chdir(Path(a.root).expanduser().resolve())
        YOLO(str(ck), task="detect").train(**opts)
        return
    c, model, opts, out, n = plan(a)
    show(
        {
            "model_source": str(model),
            "dataset": c["data"]["dataset"],
            "modality": c["data"]["modality"],
            "world_size": n,
            "batch_total": opts["batch"],
            "batch_per_device": opts["batch"] // n,
            "output": str(out),
            "train_args": opts,
        }
    )
    if a.dry_run:
        return
    from ultralytics import YOLO, __version__

    print(f"[Ultralytics] {__version__}", flush=True)
    # Native YOLO.train spawns its own DDP workers. No custom callbacks or nested torchrun.
    os.chdir(Path(a.root).expanduser().resolve())
    yolo = YOLO(str(model), task="detect")
    yolo.train(**opts)
    actual = Path(yolo.trainer.save_dir).resolve()
    save_yaml(actual / "baseline_resolved.yaml", c)
    save_yaml(
        actual / "baseline_provenance.yaml",
        {
            "ultralytics": __version__,
            "model_source": str(model),
            "train_args": opts,
            "dataset_yaml": opts["data"],
            "batch_per_device": opts["batch"] // n,
        },
    )
    print(f"[SAVED] {actual}", flush=True)


if __name__ == "__main__":
    main()
