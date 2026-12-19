"""Full resolution ROI exports and AOPF head routing maps."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from engine.evaluator import prepare_semantic_ground_truth, tensor_to_bgr
from engine.native_roi_visualization import annotated_model_roi, save_native_views
from engine.runner import load_cfg, make_loader
from engine.runtime import autocast_context, preprocess_batch, select_device
from engine.weights import load_model_weights
from models.model import Detector


def rect(im, xyxy, color, label=None):
    x1, y1, x2, y2 = np.rint(np.asarray(xyxy)).astype(int).tolist()
    cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(
            im,
            label,
            (max(0, x1), max(15, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def tile(im, title, side):
    im = cv2.resize(im, (side, side))
    out = cv2.copyMakeBorder(
        im, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    cv2.putText(
        out,
        title,
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    return out


def visualize(batch, pred, x, index, net, side, conf, path):
    rgb = tensor_to_bgr(batch["rgb_img"][0]).copy()
    tir = tensor_to_bgr(batch["tir_img"][0]).copy()
    sem = tensor_to_bgr(batch["rgb_semantic_img"][0]).copy()
    gt = prepare_semantic_ground_truth(batch, 0)
    for box in gt["bboxes"].detach().cpu().numpy():
        rect(sem, box, (0, 200, 0), "GT")
    for box, score in zip(
        pred["bboxes"].detach().cpu().numpy(), pred["conf"].detach().cpu().numpy()
    ):
        if score >= conf:
            rect(sem, box, (0, 210, 255), f"{score:.2f}")
    p = x["p"]
    k = net.num_rois
    if net.use_acri:
        for j in range(k):
            for im, orig, extent in [
                (rgb, p["origin"][0, j], p["extent"][0, j]),
                (tir, x["tir_origin"][j], x["tir_extent"][j]),
            ]:
                h, w = im.shape[:2]
                lo = orig.detach().float().cpu().numpy()
                hi = lo + extent.detach().float().cpu().numpy()
                rect(
                    im,
                    np.r_[lo, hi] * [w, h, w, h],
                    (255, 160, 20) if j == 0 else (50, 200, 255),
                    f"ROI {j + 1}",
                )
    panels = [
        tile(rgb, "RGB source" if net.use_acri else "RGB full frame", side),
        tile(tir, "TIR source", side),
        tile(sem, "GT (green) / prediction (yellow)", side),
    ]
    cache = x.get("aopf_cache")
    attention_peaks = {}
    aopf_routes = {}
    aopf_head_routes = {}
    if cache is not None and "aopf_levels" in cache:
        for level, c in cache["aopf_levels"].items():
            attention_peaks[level] = (
                c["a"].float().max(2).values.mean(1).detach().cpu().numpy()
            )
            aopf_routes[level] = c["route"].detach().cpu().numpy()
            if "route_heads" in c:
                aopf_head_routes[level] = c["route_heads"].detach().cpu().numpy()
    for j in range(k):
        prefix = f"ROI {j + 1}" if net.use_acri else "Full frame"
        panels.append(
            tile(
                annotated_model_roi(batch, x, j, net, conf, "rgb", tensor_to_bgr),
                prefix + " RGB (GT + pred)",
                side,
            )
        )
        panels.append(
            tile(
                annotated_model_roi(batch, x, j, net, conf, "tir", tensor_to_bgr),
                prefix + " TIR (GT)",
                side,
            )
        )
        for level, attention_peak in attention_peaks.items():
            heat = cv2.applyColorMap(
                np.uint8(np.clip(attention_peak[j], 0, 1) * 255), cv2.COLORMAP_TURBO
            )
            panels.append(
                tile(heat, prefix + " " + level.upper() + " attention peak", side)
            )
        for level, route in aopf_routes.items():
            # BGR = T3, T4, T5 weights; brightness zero for unavailable locations.
            colors = np.uint8(np.clip(route[j].transpose(1, 2, 0), 0, 1) * 255)
            panels.append(
                tile(
                    colors, prefix + " " + level.upper() + " route T3/B T4/G T5/R", side
                )
            )
        for level, route in aopf_head_routes.items():
            # AOPF27 Full: 2-column head mosaic, left-to-right and top-to-bottom.
            maps = [
                np.uint8(np.clip(x.transpose(1, 2, 0), 0, 1) * 255) for x in route[j]
            ]
            if len(maps) % 2:
                maps.append(np.zeros_like(maps[0]))
            mosaic = np.concatenate(
                [
                    np.concatenate(maps[k : k + 2], axis=1)
                    for k in range(0, len(maps), 2)
                ],
                axis=0,
            )
            panels.append(
                tile(
                    mosaic,
                    prefix + " " + level.upper() + " per-head routes (row-major)",
                    side,
                )
            )
    while len(panels) % 3:
        panels.append(np.full_like(panels[0], 255))
    img = np.concatenate(
        [np.concatenate(panels[i : i + 3], axis=1) for i in range(0, len(panels), 3)],
        axis=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise IOError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default="configs/experiments/AOPF/27_AOPF_EQ640_Full.yaml")
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--num", type=int, default=12)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--side", type=int, default=640)
    p.add_argument("--save-dir", "--out", dest="out", default=None)
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    if not 0 <= a.conf <= 1 or a.side < 64 or a.num < 0:
        p.error("invalid --conf, --side or --num")
    cfg = load_cfg(a.cfg)
    device = select_device(a.device)
    net = Detector(cfg, pretrained=False).to(device)
    ck = load_model_weights(net, a.weights, cfg)
    net.set_epoch(ck["epoch"])
    net.eval()
    loader, _ = make_loader(cfg, a.split, 1, 0)
    ds = loader.dataset
    ids = (
        a.indices
        if a.indices is not None
        else list(range(len(ds) if a.num == 0 else min(a.num, len(ds))))
    )
    if any(i < 0 or i >= len(ds) for i in ids):
        raise IndexError("dataset index out of range")
    loader = DataLoader(
        Subset(ds, ids),
        batch_size=1,
        shuffle=False,
        num_workers=a.workers,
        collate_fn=ds.collate_fn,
    )
    out = (
        Path(a.out)
        if a.out
        else Path(cfg["output"]["project"])
        / cfg["output"]["name"]
        / "visualizations"
        / a.split
    )
    with torch.inference_mode():
        for index, b in zip(ids, loader):
            b = preprocess_batch(b, device)
            with autocast_context(device, cfg["train"]["amp"] and not a.fp32):
                pred, x = net.predict(b)
            overview_path = out / f"{index:06d}.png"
            visualize(b, pred[0], x, index, net, a.side, a.conf, overview_path)
            save_native_views(b, pred[0], x, index, net, a.conf, overview_path)
    print("[SAVED]", out)


if __name__ == "__main__":
    main()
