from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import torch
from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss


def get_layer_input(module: nn.Module, x, outputs: List):
    f = module.f
    if f == -1:
        return x
    if isinstance(f, int):
        return outputs[f]
    return [x if j == -1 else outputs[j] for j in f]


def discover_fusion_indices(model: DetectionModel) -> List[int]:
    backbone_len = len(model.yaml["backbone"])
    indices = set()
    indices.add(backbone_len - 1)
    for module in list(model.model)[backbone_len:]:
        f = module.f
        if isinstance(f, int):
            refs = [f]
        else:
            refs = list(f)
        for ref in refs:
            if isinstance(ref, int) and 0 <= ref < backbone_len:
                indices.add(ref)
    return sorted(indices)


class RGBTDetectionModel(nn.Module):
    """Two YOLO26s backbones, one RGB-coordinate detection head."""

    def __init__(self, model_name, pretrained, verbose):
        super().__init__()
        root = Path(__file__).resolve().parents[1] / "configs"
        path = root / "models/yolo26" / f"{model_name}.yaml"
        rgb = DetectionModel(cfg=str(path), ch=3, nc=1, verbose=False)
        tir = DetectionModel(cfg=str(path), ch=3, nc=1, verbose=False)
        if pretrained:
            w = root / "weights/yolo26" / f"{model_name}.pt"
            if not w.is_file():
                raise FileNotFoundError(w)
            base = YOLO(str(w)).model
            rgb.load(base, verbose=verbose)
            tir.load(base, verbose=verbose)
        self.backbone_len = len(rgb.yaml["backbone"])
        self.model = rgb.model
        self.tir_backbone = nn.ModuleList(list(tir.model[: self.backbone_len]))
        self.stride = rgb.stride.clone()
        self.end2end = rgb.end2end
        if not self.end2end:
            raise RuntimeError(
                "YOLO26 end2end is required. Use the original tcy environment or the tested ultralytics==8.4.46."
            )
        self.nc = 1
        self.names = {0: "UAV"}
        self.args = SimpleNamespace(**deepcopy(DEFAULT_CFG_DICT))
        self.fusion_indices = discover_fusion_indices(rgb)
        self.criterion = None

    def loss(self, batch, preds):
        if self.criterion is None:
            self.criterion = E2ELoss(self)
        return self.criterion(
            preds,
            dict(
                img=batch["rgb_img"],
                cls=batch["rgb_cls"],
                bboxes=batch["rgb_bboxes"],
                batch_idx=batch["rgb_batch_idx"],
            ),
        )

    @staticmethod
    def _run_layers(layers, x: torch.Tensor) -> Tuple[torch.Tensor, List]:
        outputs = []
        for module in layers:
            module_input = get_layer_input(module, x, outputs)
            x = module(module_input)
            outputs.append(x)
        return (x, outputs)

    def forward_rgb_backbone(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        layers = list(self.model)[: self.backbone_len]
        _, outputs = self._run_layers(layers, rgb)
        return outputs

    def forward_tir_backbone(self, tir: torch.Tensor) -> List[torch.Tensor]:
        _, outputs = self._run_layers(self.tir_backbone, tir)
        return outputs

    def forward_head(self, backbone_outputs: List):
        if len(backbone_outputs) != self.backbone_len:
            raise ValueError(
                f"\nbackbone_outputs 长度错误:\ngot={len(backbone_outputs)}\nexpected={self.backbone_len}"
            )
        outputs = list(backbone_outputs)
        x = outputs[self.backbone_len - 1]
        head_layers = list(self.model)[self.backbone_len :]
        for module in head_layers:
            module_input = get_layer_input(module, x, outputs)
            x = module(module_input)
            outputs.append(x)
        return x
