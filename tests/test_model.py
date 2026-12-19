"""CPU checks with real YOLO26s layers, no dataset or trained weights required."""

import unittest
from copy import deepcopy

import torch

from engine.config import load_cfg
from models.aopf import distribution, masked_route
from models.model import Detector


def sample(acri):
    side = 1920 if acri else 640

    def letterbox(ratio, pad):
        return [dict(ratio=ratio, pad=(0, pad))]

    labels = torch.tensor([[0.4, 0.4, 0.03, 0.02]])
    return dict(
        rgb_img=torch.rand(1, 3, side, side),
        rgb_semantic_img=torch.rand(1, 3, 640, 640),
        tir_img=torch.rand(1, 3, 640, 640),
        rgb_ratio_pad=letterbox(side / 1920, side // 8),
        rgb_semantic_ratio_pad=letterbox(1 / 3, 80),
        tir_ratio_pad=letterbox(1.0, 0),
        rgb_ori_shape=[(1440, 1920)],
        tir_ori_shape=[(640, 640)],
        rgb_bboxes=labels,
        rgb_semantic_bboxes=labels.clone(),
        tir_bboxes=torch.tensor([[0.8, 0.6, 0.04, 0.03]]),
        rgb_batch_idx=torch.arange(1),
        tir_batch_idx=torch.arange(1),
        rgb_cls=torch.zeros(1, 1),
        tir_cls=torch.zeros(1, 1),
    )


class TestModel(unittest.TestCase):
    def test_mask(self):
        x = torch.randn(1, 4, 3, 2, 2)
        mask = torch.zeros_like(x)
        for out in (distribution(x, mask), masked_route(x, mask.bool(), 2)):
            self.assertTrue(torch.equal(out, mask))

    def run_model(self, acri, aopf):
        torch.manual_seed(10)
        cfg = deepcopy(load_cfg())
        cfg["model"].update(use_acri=acri, use_aopf=aopf)
        if not acri:
            cfg["data"]["rgb_imgsz"] = 640
        model = Detector(cfg, pretrained=False, verbose=False)
        model.load_state_dict(model.state_dict(), strict=True)
        if acri and aopf:
            self.assertEqual(sum(p.numel() for p in model.parameters()), 17116316)
        batch = sample(acri)
        model.eval()
        with torch.no_grad():
            pred, x = model.predict(batch)
            self.assertEqual(len(pred), 1)
            self.assertEqual(x["rgb"].shape, (2 if acri else 1, 3, 640, 640))
            self.assertEqual(x["tir"].shape, x["rgb"].shape)
            self.assertEqual(bool(x["aopf_cache"]), aopf)
            if aopf:
                for l, w in zip(("p3", "p4", "p5"), (80, 40, 20)):
                    self.assertEqual(
                        x["aopf_cache"]["aopf_levels"][l]["route_heads"].shape[1:],
                        (4, 3, w, w),
                    )
            model.diagnostics(batch, x)
        del x, pred
        model.train()
        loss, _ = model(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        if aopf:
            self.assertIsNotNone(model.aopf.query.p3.weight.grad)
        if acri:
            self.assertIsNotNone(next(model.acri.parameters()).grad)

    def test_full(self):
        self.run_model(True, True)

    def test_only_acri(self):
        self.run_model(True, False)

    def test_only_aopf(self):
        self.run_model(False, True)

    def test_base(self):
        self.run_model(False, False)


if __name__ == "__main__":
    unittest.main()
