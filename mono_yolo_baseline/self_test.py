"""CPU config/CLI and mocked trainer interface checks (no real YOLO training)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

from . import summary, train, val
from .common import load_yaml


def invoke(mod, args):
    with (
        patch.object(sys, "argv", [mod.__name__, *map(str, args)]),
        contextlib.redirect_stdout(io.StringIO()) as out,
    ):
        mod.main()
    return out.getvalue()


def main():
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("UAV-CB-RGB", "UAV-CB-TIR", "LRDD_v3-RGB", "LRDD_v3-TIR"):
            p = root / "configs/datasets" / f"{name}.yaml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [uav]\n"
            )
        for name, family in [
            ("yolo26s", "yolo26"),
            ("yolo26m", "yolo26"),
            ("yolo11n", "yolo11"),
            ("yolo26x", "yolo26"),
        ]:
            for d, ext in [("weights", "pt"), ("models", "yaml")]:
                p = root / "configs" / d / family / f"{name}.{ext}"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
        base = ["--root", root]
        for model, ds, mode, imgsz, device, batch in [
            ("yolo26s", "uavcb", "rgb", 640, "5,6", 32),
            ("yolo26m", "lrdd", "rgb", 3840, "0,1,2,3", 4),
            ("yolo11n", "lrdd", "tir", 512, "6", 8),
            ("yolo26x", "uavcb", "tir", 1920, "cpu", 1),
        ]:
            output = json.loads(
                invoke(
                    train,
                    base
                    + [
                        "--model",
                        model,
                        "--dataset",
                        ds,
                        "--modality",
                        mode,
                        "--imgsz",
                        imgsz,
                        "--device",
                        device,
                        "--batch",
                        batch,
                        "--dry-run",
                    ],
                )
            )
            assert output["train_args"]["epochs"] == 100
            assert output["train_args"]["imgsz"] == imgsz
            assert output["batch_total"] == batch
            assert output["batch_per_device"] == batch // output["world_size"]
            assert output["model_source"].endswith(f"{model}.pt")
        assert json.loads(
            invoke(train, base + ["--model", "yolo26s", "--scratch", "--dry-run"])
        )["model_source"].endswith(".yaml")
        for bad in (
            ["--device", "0,1", "--batch", "3"],
            ["--imgsz", "641"],
            ["--device", "0,0"],
        ):
            try:
                invoke(train, base + bad + ["--dry-run"])
            except ValueError:
                pass
            else:
                raise AssertionError(f"Accepted invalid options: {bad}")

        # Native APIs are mocked: verify the exact arguments and output contract.
        class FakeYOLO:
            def __init__(self, path, task):
                self.model = types.SimpleNamespace(
                    parameters=lambda: [types.SimpleNamespace(numel=lambda: 123000)]
                )

            def train(self, **kw):
                assert (
                    kw["epochs"] == 100 and kw["device"] == "5,6" and kw["batch"] == 32
                )
                out = Path(kw["project"]) / kw["name"]
                (out / "weights").mkdir(parents=True)
                (out / "weights/best.pt").touch()
                import yaml

                (out / "args.yaml").write_text(yaml.safe_dump(kw))
                self.trainer = types.SimpleNamespace(save_dir=out)

            def val(self, **kw):
                assert (
                    kw["imgsz"] == 1920
                    and kw["split"] == "test"
                    and kw["data"].endswith("LRDD_v3-TIR.yaml")
                )
                return types.SimpleNamespace(
                    box=types.SimpleNamespace(
                        mp=0.8, mr=0.7, map50=0.75, map75=0.5, map=0.6
                    ),
                    speed={"inference": 10.0},
                    save_dir=Path(kw["project"]) / kw["name"],
                )

        fake = types.SimpleNamespace(YOLO=FakeYOLO, __version__="mock")
        try:
            with (
                patch.dict(sys.modules, {"ultralytics": fake}),
                patch.object(val, "calculate_flops", return_value=23.0),
            ):
                invoke(
                    train,
                    base
                    + [
                        "--model",
                        "yolo26s",
                        "--dataset",
                        "lrdd",
                        "--modality",
                        "tir",
                        "--imgsz",
                        "1920",
                    ],
                )
                out = (
                    root
                    / "mono_yolo_baseline/runs/yolo26s_lrdd_tir_1920_100e_bs32_seed0_pt"
                )
                assert (out / "baseline_resolved.yaml").is_file()
                assert (
                    load_yaml(out / "baseline_provenance.yaml")["batch_per_device"]
                    == 16
                )
                try:
                    invoke(
                        train,
                        base
                        + [
                            "--model",
                            "yolo26s",
                            "--dataset",
                            "lrdd",
                            "--modality",
                            "tir",
                            "--imgsz",
                            "1920",
                            "--dry-run",
                        ],
                    )
                except FileExistsError:
                    pass
                else:
                    raise AssertionError("Existing run not protected")
                invoke(val, base + ["--weights", out / "weights/best.pt"])
                metrics = next(
                    (root / "mono_yolo_baseline/evaluation").rglob(
                        "baseline_metrics.json"
                    )
                )
                assert json.loads(metrics.read_text())["AP5095_pct"] == 60
                assert json.loads(metrics.read_text())["FLOPs_G"] == 23.0
                assert (
                    json.loads(metrics.read_text())["inference_only_FPS_estimate"]
                    == 100
                )
                csv = root / "summary.csv"
                invoke(
                    summary,
                    ["--dir", root / "mono_yolo_baseline/evaluation", "--out", csv],
                )
                assert "AP5095_pct" in csv.read_text(encoding="utf-8-sig")
        finally:
            os.chdir(cwd)
    print(
        "PASS: CLI/config, validation guards, output isolation, mocked train/val/summary. Real YOLO/DDP not tested."
    )


if __name__ == "__main__":
    main()
