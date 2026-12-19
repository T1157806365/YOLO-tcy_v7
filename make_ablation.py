"""Derive isolated ablation configs from Full, without duplicating any model code."""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml

from engine.config import DEFAULT_CFG, load_cfg

CASES = {"Base": (False, False), "Only_ACRI": (True, False), "Only_AOPF": (False, True)}


def traincc(path, cfg):
    """Build copyable Bash snippets for this YAML, without executing any commands."""
    from shlex import quote

    name = cfg["output"]["name"]
    run = Path(cfg["output"]["project"]) / name
    log = quote(f"logs/{name}.log")
    pid = quote(f"pid/{name}.pid")
    weights = quote(str(run / "weights" / "best.pt"))
    arg = quote(str(path))
    model = cfg["model"]
    root = "/mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7"
    setup = ["conda activate tcy", f"cd {root}"]
    val = [
        "python -u val.py", f"--cfg {arg}", f"--weights {weights}", "--split test",
        "--device 0", "--batch 4", "--workers 4", "--warmup 10",
    ]
    if model["use_acri"] and model["use_aopf"]:
        val.append("--son-lean")
    val.append("--plots")
    vis = [
        "python -u visualize.py", f"--cfg {arg}", f"--weights {weights}", "--split test",
        "--device 0", "--conf 0.25", "--side 400",
        "--indices 0 50 100 150 200 250 300 350 400 450 500 550 600",
    ]
    train = ["nohup python -u train.py", f"--cfg {arg}", f"> {log} 2>&1 &"]
    sep = " " + chr(92) + "\n  "
    blocks = [
        setup + ["mkdir -p logs pid", sep.join(train), f"echo $! > {pid}", f"tail -f {log}"],
        setup + [sep.join(val)],
        setup + [sep.join(vis)],
    ]
    code = "\n\n".join("\n".join(block) for block in blocks)
    return "traincc: |\n" + "\n".join("  " + s if s else "" for s in code.splitlines()) + "\n\n"


def generate(dest):
    cfg = load_cfg()
    if not (cfg["model"]["use_acri"] and cfg["model"]["use_aopf"]):
        raise ValueError(f"Keep both modules enabled in {DEFAULT_CFG}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, (acri, aopf) in CASES.items():
        d = deepcopy(cfg)
        d["model"].update(use_acri=acri, use_aopf=aopf)
        if not acri:
            d["data"]["rgb_imgsz"] = d["data"]["rgb_semantic_imgsz"]
            d["loss"]["proposal"] = 0.0
        d["output"]["name"] = (
            f"yolo26s_UAVCB_27_{name}_{d['train']['epochs']}e_seed{d['train']['seed']}"
        )
        path = dest / f"27_{name}.yaml"
        if path.exists():
            print("[EXISTS]", path)
            continue
        with path.open("x", encoding="utf8") as f:
            f.write(traincc(path, d))
            yaml.safe_dump(d, f, sort_keys=False)
        load_cfg(path)
        print("[SAVED]", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="configs/experiments/ablations")
    generate(parser.parse_args().out)
