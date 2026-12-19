"""One-time, local import of the selected Full checkpoint and official pretraining files."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import torch

from engine.config import DEFAULT_CFG, load_cfg
from models.model import Detector

ROOT = Path(__file__).resolve().parent
FULL_RUN = "yolo26s_UAVCB_27_AOPF_EQ640_Full_100e_seed0"
OUT = ROOT / "checkpoints/27_AOPF_EQ640_Full.pt"


def publish(path, writer):
    """Atomic no-clobber publication in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        writer(temp)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def copy_pretraining(source):
    for spec in sorted((ROOT / "configs/models").glob("*/*.yaml")):
        rel = Path("configs/weights") / spec.parent.name / (spec.stem + ".pt")
        src, dest = source / rel, ROOT / rel
        if not src.is_file():
            continue
        if dest.exists():
            print("[EXISTS]", dest)
            continue
        publish(dest, lambda p: shutil.copyfile(src, p))
        print("[COPIED]", rel)
    if not (ROOT / "configs/weights/yolo26/yolo26s.pt").is_file():
        print(
            "[NOTICE] New training requires configs/weights/yolo26/yolo26s.pt. Validation does not."
        )


def verify(ck, cfg):
    if ck.get("architecture") != "v6_aopf26_p345":
        raise ValueError("Wrong source checkpoint family")
    old = ck["config"]["model"]
    n = old["naci"]
    a = n["aopf"]
    m = cfg["model"]
    if not (
        m["use_acri"]
        and m["use_aopf"]
        and old["ablation"]["use_acri"]
        and not old["ablation"]["use_alga"]
        and old["fusion"] == "add"
        and old["tir_reuse"]["level"] == "raw"
        and old["acri"]["topk"] == 2
        and n["enabled"]
        and a["enabled"]
        and a["headwise_routing"]
        and n["transfer"] == "full"
        and n["tir_local_input"] == 640
        and n["levels"] == [3, 4, 5]
        and n["observation_stride"] == 1
        and n["head_dim"] * n["heads"] == a["key_dim"]
    ):
        raise ValueError("Expected the original ACRI + 27 Full architecture")
    if set(a) - set(m["aopf"]) - {"enabled", "headwise_routing"}:
        raise ValueError("Unexpected AOPF variant or extension")
    for key in ("name", "local_input", "min_visible"):
        if m[key] != old[key]:
            raise ValueError(f"Incompatible {key}")
    if old["nc"] != 1 or ck["config"]["data"] != cfg["data"]:
        raise ValueError("Expected the original single-class dataset settings")
    for key, val in m["acri"].items():
        orig = old["acri"].get(key, old.get(key, old["tir_reuse"].get(key)))
        if orig != val:
            raise ValueError(f"Incompatible ACRI parameter {key}")
    for key, val in m["aopf"].items():
        if a.get(key, n.get(key)) != val:
            raise ValueError(f"Incompatible AOPF parameter {key}")


def convert(source, out):
    if out.exists():
        raise FileExistsError(f"{out} exists. Choose a different --out.")
    cfg = load_cfg(ROOT / DEFAULT_CFG)
    ck = torch.load(source, map_location="cpu", weights_only=False)
    verify(ck, cfg)
    state = {
        ("aopf." + k[5:] if k.startswith("naci.") else k): v
        for k, v in ck["model"].items()
    }
    if len(state) != len(ck["model"]):
        raise ValueError("State key collision")
    model = Detector(cfg, pretrained=False, verbose=False)
    model.load_state_dict(state, strict=True)
    new = dict(
        architecture=model.architecture,
        model=state,
        config=cfg,
        epoch=int(ck["epoch"]),
        source_checkpoint=str(source.resolve()),
    )
    publish(out, lambda p: torch.save(new, p))
    print(f"[STRICT] {len(state)} state entries, epoch {new['epoch'] + 1}")
    print("[SAVED]", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT.parent / "YOLO-tcy_v6",
        help="Source project, read only",
    )
    parser.add_argument("--weights", type=Path, help="Trusted original 27 Full best.pt")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pretrain-only", action="store_true")
    args = parser.parse_args()
    if args.weights and args.pretrain_only:
        parser.error("Select a checkpoint or --pretrain-only")
    if not args.weights:
        if not args.root.is_dir():
            raise FileNotFoundError(args.root)
        copy_pretraining(args.root)
    if args.pretrain_only:
        return
    src = args.weights or args.root / "runs/aopf" / FULL_RUN / "weights/best.pt"
    if not args.weights and not src.is_file():
        print("[SKIP] No trained 27 Full checkpoint at", src)
        return
    convert(src, args.out)


if __name__ == "__main__":
    main()
