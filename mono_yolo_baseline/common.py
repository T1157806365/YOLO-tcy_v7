from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DEFAULT_CONFIG = PACKAGE / "config.yaml"


def load_yaml(path):
    with Path(path).open(encoding="utf-8") as f:
        value = yaml.safe_load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def merge(base, patch):
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def config(path):
    default = load_yaml(DEFAULT_CONFIG)
    if Path(path).resolve() == DEFAULT_CONFIG.resolve():
        return default
    return merge(default, load_yaml(path))


def resolve(root, path):
    p = Path(path).expanduser()
    return (p if p.is_absolute() else root / p).resolve()


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def devices(value):
    if isinstance(value, (tuple, list)):
        tokens = [str(x).strip() for x in value]
    else:
        tokens = str(value).strip().split(",")
    if tokens == ["cpu"]:
        return "cpu", 1
    if not tokens or any(not re.fullmatch(r"\d+", s) for s in tokens):
        raise ValueError(
            "device must be cpu, a GPU index, or comma-separated GPU indices"
        )
    ids = [int(x) for x in tokens]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated GPU indices")
    return ",".join(map(str, ids)), len(ids)


def size(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value % 32
    ):
        raise ValueError("imgsz must be a positive integer multiple of 32")
    return value


def batch_size(value, n):
    if isinstance(value, bool) or not isinstance(value, int) or value < n or value % n:
        raise ValueError(
            f"batch must be a positive TOTAL integer divisible by {n} device(s)"
        )
    return value


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", value
    ):
        raise ValueError(f"Invalid experiment name: {value!r}")
    return value


def model_path(m, root):
    name = str(m["name"]).lower()
    safe_name(name)
    match = re.fullmatch(r"(yolo(?:v)?\d+)[nslmxte](?:u)?(?:[-_][a-z0-9-]+)?", name)
    # Explicit model paths also allow repository-specific names.
    use_weights = bool(m["pretrained"])
    key = "weights" if use_weights else "yaml"
    setting = m.get(key, "auto")
    if setting not in (None, "auto"):
        p = resolve(root, setting)
    else:
        if not match:
            raise ValueError(
                f"Cannot infer model family from {name!r}; set model.{key} explicitly"
            )
        family = match.group(1).replace("yolov", "yolo")
        parent = "weights" if use_weights else "models"
        suffix = ".pt" if use_weights else ".yaml"
        p = resolve(root, f"configs/{parent}/{family}/{name}{suffix}")
    require_file(p)
    if p.suffix.lower() not in ({".pt"} if use_weights else {".yaml", ".yml"}):
        raise ValueError(f"Incorrect model file type: {p}")
    return p


def data_path(d, root):
    modality = str(d["modality"]).lower()
    if modality not in {"rgb", "tir"}:
        raise ValueError("modality must be rgb or tir")
    if d.get("yaml"):
        p = require_file(resolve(root, d["yaml"]))
    else:
        try:
            p = require_file(resolve(root, d["registry"][d["dataset"]][modality]))
        except KeyError as e:
            raise ValueError("Unknown dataset/modality; set --data or data.yaml") from e
    y = load_yaml(p)
    if not y.get("train") or not y.get("val"):
        raise ValueError(f"Dataset YAML must contain train and val: {p}")
    if not ("names" in y or "nc" in y):
        raise ValueError(f"Dataset YAML must contain names or nc: {p}")
    return p, y


def add_shared(p):
    p.add_argument("--cfg", default=str(DEFAULT_CONFIG))
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--dataset", help="registry name, e.g. uavcb or lrdd")
    p.add_argument("--modality", choices=["rgb", "tir"])
    p.add_argument(
        "--data", help="explicit dataset YAML (relative to project root or absolute)"
    )
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device", help="e.g. 5,6 or 6 or cpu")
    p.add_argument("--batch", type=int, help="total batch across GPUs")
    p.add_argument("--workers", type=int)
    p.add_argument("--name")
    p.add_argument("--dry-run", action="store_true")


def apply_shared(c, args, section):
    if args.dataset is not None:
        c["data"]["dataset"] = args.dataset
    if args.modality is not None:
        c["data"]["modality"] = args.modality
    if (args.dataset is not None or args.modality is not None) and args.data is None:
        c["data"]["yaml"] = None
    if args.data is not None:
        c["data"]["yaml"] = args.data
    for k in ("imgsz", "device", "batch", "workers"):
        value = getattr(args, k)
        if value is not None:
            c[section][k] = value
    if args.name is not None:
        c["output"]["name"] = args.name
    return c


def run_name(c):
    out = c["output"]["name"]
    if out not in (None, "auto"):
        return safe_name(out)
    m, d, t = c["model"], c["data"], c["train"]
    pre = "pt" if m["pretrained"] else "scratch"
    dataset = Path(d["yaml"]).stem if d.get("yaml") else d["dataset"]
    dataset = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(dataset))
    return safe_name(
        f"{m['name']}_{dataset}_{d['modality']}_{t['imgsz']}_{t['epochs']}e_bs{t['batch']}_seed{t['seed']}_{pre}"
    )


def dump_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str), flush=True)


def save_yaml(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
