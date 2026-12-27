from pathlib import Path

from .runtime import load_config

DEFAULT_CFG = "configs/experiments/AOPF/27_AOPF_EQ640_Full.yaml"


def load_cfg(path=DEFAULT_CFG):
    cfg = load_config(path)
    template = load_config(Path(__file__).resolve().parents[1] / DEFAULT_CFG)

    # Copyable terminal examples are not part of the model or checkpoint.
    cfg.pop("traincc", None)
    template.pop("traincc", None)

    def check_keys(x, ref, name):
        if isinstance(ref, dict):
            if not isinstance(x, dict):
                raise ValueError(f"{name} must be a mapping")
            if x.keys() != ref.keys():
                raise ValueError(
                    f"{name} missing {ref.keys() - x.keys()}, unexpected {x.keys() - ref.keys()}"
                )
            for k, v in ref.items():
                check_keys(x[k], v, name + "." + k)
        elif isinstance(ref, bool) and type(x) != bool:
            raise ValueError(f"{name} must be boolean")

    check_keys(cfg, template, "config")
    m = cfg["model"]
    d = cfg["data"]
    a = m["acri"]
    p = m["aopf"]
    t = cfg["train"]
    # EQ1920_ABLATION: no ACRI; all detector and loader grids must be 1920.
    eq1920 = (
        m["name"] == "yolo26s"
        and not m["use_acri"]
        and m["local_input"] == d["rgb_imgsz"] == d["rgb_semantic_imgsz"] == d["tir_imgsz"] == 1920
    )
    if (
        m["name"] != "yolo26s"
        or m["local_input"] != 640
        or d["rgb_semantic_imgsz"] != 640
        or d["tir_imgsz"] != 640
    ) and not eq1920:
        raise ValueError("Expected YOLO26s with 640 semantic and local inputs")
    if m["use_acri"]:
        if d["rgb_imgsz"] != 1920 or not 32 <= a["min_crop"] <= a["max_crop"] <= 1920:
            raise ValueError("Invalid ACRI crop bounds or input")
        if (
            a["heads"] < 1
            or a["dim"] % 8
            or a["dim"] % a["heads"]
            or min(a["tokens"], a["candidate_pool"]) < 2
            or a["hypotheses"] < 1
        ):
            raise ValueError("Invalid ACRI dimensions")
    else:
        d["rgb_imgsz"] = d["rgb_semantic_imgsz"]
        cfg["loss"]["proposal"] = 0.0
    if m["use_aopf"]:
        if (
            min(
                p["heads"],
                p["key_dim"],
                p["value_dim"],
                p["roi_chunk"],
                p["temperature"],
                p["routing_temperature"],
                p["cross_level_sigma"],
            )
            <= 0
            or p["key_dim"] % p["heads"]
            or p["value_dim"] % p["heads"]
        ):
            raise ValueError("Invalid AOPF dimensions or temperatures")
        for level in ("p3", "p4", "p5"):
            if (
                p[level]["radius"] < 0
                or p[level]["spatial_sigma"] <= 0
                or p["cross_level_radius"] < 0
            ):
                raise ValueError("Invalid search window")
    if (
        t["optimizer"] != "SGD"
        or min(
            t["epochs"], t["batch"], t["accumulate"], t["val_interval"], t["val_batch"]
        )
        < 1
    ):
        raise ValueError("Expected SGD and positive training sizes")
    if not (0 < m["min_visible"] <= 1):
        raise ValueError("Invalid visibility threshold")
    return cfg
