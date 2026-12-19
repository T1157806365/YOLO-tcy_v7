from pathlib import Path

import yaml


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dataset_yaml(path):
    p = Path(path).expanduser()
    if not p.is_absolute() and not p.is_file():
        p = Path(__file__).resolve().parents[1] / p
    return p.resolve(strict=True)
