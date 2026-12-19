"""Original-pixel RGB/TIR visualizations, used only by visualize.py."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

LOCAL_KEY = "local_detections"
GT_COLOR = (40, 220, 40)
PRED_COLOR = (0, 210, 255)
ROI_COLORS = ((255, 160, 20), (220, 65, 210), (55, 190, 245))


def arr(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def boxes(x):
    return arr(x).reshape(-1, 4)


def ratio_and_pad(meta):
    # The paired dataset returns {'ratio': scalar, 'pad': (left, top)}.
    ratio = arr(meta["ratio"]).ravel()
    if ratio.size == 1:
        ratio = np.repeat(ratio, 2)
    pad = arr(meta["pad"]).reshape(2)
    if ratio.size != 2 or not np.isfinite(ratio).all() or (ratio <= 0).any():
        raise ValueError(f"Invalid letterbox ratio: {ratio}")
    return np.tile(ratio, 2), np.tile(pad, 2)


def xywh_to_xyxy(b):
    b = boxes(b)
    return np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), 1)


def hw4(hw):
    h, w = hw
    return np.array([w, h, w, h], dtype=np.float64)


def unletterbox(b, meta):
    r, p = ratio_and_pad(meta)
    return (boxes(b) - p) / r


def clip_box(b, bounds):
    b = boxes(b).copy()
    bounds = arr(bounds).reshape(4)
    b[:, :2] = np.maximum(b[:, :2], bounds[:2])
    b[:, 2:] = np.minimum(b[:, 2:], bounds[2:])
    ok = np.isfinite(b).all(1) & (b[:, 2:] > b[:, :2]).all(1)
    return b, ok


def source_info(batch, x, net, mod):
    if mod == "tir":
        key = "tir"
    elif not net.use_acri and tuple(x["rgb"].shape[-2:]) == tuple(
        batch["rgb_semantic_img"].shape[-2:]
    ):
        key = "rgb_semantic"
    else:
        key = "rgb"
    return tuple(batch[key + "_img"].shape[-2:]), batch[key + "_ratio_pad"][0]


def original_gt(batch, mod):
    idx = arr(batch[mod + "_batch_idx"]).reshape(-1) == 0
    b = xywh_to_xyxy(arr(batch[mod + "_bboxes"])[idx])
    return unletterbox(
        b * hw4(batch[mod + "_img"].shape[-2:]), batch[mod + "_ratio_pad"][0]
    )


def original_final_pred(batch, pred, conf):
    b = unletterbox(pred["bboxes"], batch["rgb_semantic_ratio_pad"][0])
    scores = arr(pred["conf"]).reshape(-1)
    ok = scores >= conf
    return b[ok], scores[ok]


def original_roi(batch, x, net, mod, j):
    if mod == "rgb":
        o = arr(x["p"]["origin"][0, j])
        e = arr(x["p"]["extent"][0, j])
    else:
        o = arr(x["tir_origin"][j])
        e = arr(x["tir_extent"][j])
    hw, meta = source_info(batch, x, net, mod)
    rect = unletterbox(np.r_[o, o + e] * hw4(hw), meta)[0]
    if not np.isfinite(rect).all() or (rect[2:] <= rect[:2]).any():
        raise ValueError(f"Invalid {mod} ROI {j + 1}: {rect}")
    return rect


def local_to_original(b, roi, local_hw):
    b = boxes(b)
    extent = roi[2:] - roi[:2]
    return b / hw4(local_hw) * np.tile(extent, 2) + np.tile(roi[:2], 2)


def original_to_local(b, roi, local_hw):
    extent = roi[2:] - roi[:2]
    return (boxes(b) - np.tile(roi[:2], 2)) / np.tile(extent, 2) * hw4(local_hw)


def local_pred(x, j, conf):
    local = x[LOCAL_KEY][j]
    b, ok = clip_box(local["bboxes"], np.r_[0, 0, hw4(x["rgb"].shape[-2:])[:2]])
    scores = arr(local["conf"]).reshape(-1)
    keep = ok & (scores >= conf)
    return b[keep], scores[keep]


def box_draw(im, bb, color, label=None, *, bottom=False, width=None):
    """Draw coordinates in the supplied image (never resize image)."""
    h, w = im.shape[:2]
    b, ok = clip_box(bb, (0, 0, w, h))
    if not ok[0]:
        return
    x1, y1, x2, y2 = np.rint(b[0]).astype(int)
    x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
    y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
    short = min(h, w)
    thick = max(1, min(4, round(short / 500))) if width is None else width
    cv2.rectangle(im, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = float(np.clip(short / 1100, 0.38, 0.9))
        (tw, th), base = cv2.getTextSize(label, font, scale, 1)
        tx = max(0, min(x1, w - tw - 2))
        ty = y2 + th + 4 if bottom else y1 - 4
        if ty >= h:
            ty = y1 - 4
        if ty < th + 1:
            ty = y2 + th + 4
        ty = max(th + 1, min(ty, h - 1))
        cv2.rectangle(
            im,
            (tx, max(0, ty - th - 2)),
            (min(w - 1, tx + tw + 2), min(h - 1, ty + base)),
            (20, 20, 20),
            -1,
        )
        cv2.putText(im, label, (tx, ty), font, scale, color, 1, cv2.LINE_AA)


def draw_targets(im, gt, pred=None, scores=None):
    # Wider GT outline; confidence text below prediction and GT label above.
    thick = max(1, min(4, round(min(im.shape[:2]) / 500)))
    for b in boxes(gt):
        box_draw(im, b, GT_COLOR, "GT UAV", width=thick + 1)
    if pred is not None:
        for b, s in zip(boxes(pred), scores):
            box_draw(im, b, PRED_COLOR, f"UAV {s:.2f}", bottom=True, width=thick)


def annotated_model_roi(batch, x, j, net, conf, mod, tensor_to_bgr):
    im = tensor_to_bgr(x[mod][j]).copy()
    roi = original_roi(batch, x, net, mod, j)
    gt = original_to_local(original_gt(batch, mod), roi, im.shape[:2])
    if mod == "rgb":
        pred, score = local_pred(x, j, conf)
        draw_targets(im, gt, pred, score)
    else:
        draw_targets(im, gt)
    return im


def read_original(batch, mod):
    p = Path(batch[mod + "_path"][0])
    # Match the dataset decoding: RGB BGR, TIR grayscale then 3 channels.
    im = cv2.imread(str(p), cv2.IMREAD_COLOR if mod == "rgb" else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(p)
    if tuple(im.shape[:2]) != tuple(int(d) for d in batch[mod + "_ori_shape"][0]):
        raise RuntimeError(f"Native image size differs from dataset metadata: {p}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return im


def save_png(path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), im):
        raise IOError(f"Cannot write {path}")


def crop_bounds(roi, hw):
    h, w = hw
    lo = np.floor(roi[:2]).astype(int)
    hi = np.ceil(roi[2:]).astype(int)
    lo = np.clip(lo, (0, 0), (w, h))
    hi = np.clip(hi, (0, 0), (w, h))
    return np.r_[lo, hi]


def save_native_views(batch, pred, x, index, net, conf, overview_path):
    """Write original-size frames and native-pixel ROI crops, alongside existing mosaic."""
    out = Path(overview_path).with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_index": int(index),
        "confidence_threshold": float(conf),
        "rgb_prediction": "Final full image after existing cross-ROI NMS; each ROI is its own pre-cross-ROI-NMS prediction.",
        "tir_prediction": "No TIR detector head: labels are TIR ground truth, not RGB predictions.",
        "roi_boxes": "xyxy in original image pixels; native crop clips portions outside the image.",
        "modalities": {},
    }
    for mod in ("rgb", "tir"):
        im = read_original(batch, mod)
        annotated = im.copy()
        h, w = im.shape[:2]
        gt = original_gt(batch, mod)
        if mod == "rgb":
            final, final_scores = original_final_pred(batch, pred, conf)
        else:
            final, final_scores = None, None
        info = {
            "source": str(batch[mod + "_path"][0]),
            "width": w,
            "height": h,
            "rois": [],
        }
        summary["modalities"][mod] = info
        for j in range(int(net.num_rois)):
            roi = original_roi(batch, x, net, mod, j)
            bounds = crop_bounds(roi, (h, w))
            x1, y1, x2, y2 = bounds.tolist()
            entry = {
                "roi": j + 1,
                "region_xyxy": roi.tolist(),
                "clipped_crop_xyxy": bounds.tolist(),
            }
            info["rois"].append(entry)
            if net.use_acri:
                box_draw(
                    annotated, roi, ROI_COLORS[j % len(ROI_COLORS)], f"ROI {j + 1}"
                )
            if x2 <= x1 or y2 <= y1:
                entry["status"] = "ROI outside original image; no valid pixels"
                continue
            crop = im[y1:y2, x1:x2].copy()
            shift = np.tile(bounds[:2], 2)
            cg, ok = clip_box(gt, bounds)
            cg = cg[ok] - shift
            entry["visible_gt_count"] = len(cg)
            if mod == "rgb":
                lb, score = local_pred(x, j, conf)
                native = local_to_original(lb, roi, x["rgb"].shape[-2:])
                cb, ok = clip_box(native, bounds)
                cb = cb[ok] - shift
                score = score[ok]
                draw_targets(crop, cg, cb, score)
                entry["visible_prediction_count"] = len(cb)
                entry["predictions_crop_xyxy_conf"] = [
                    [*b.tolist(), float(s)] for b, s in zip(cb, score)
                ]
            else:
                draw_targets(crop, cg)
            entry["gt_crop_xyxy"] = cg.tolist()
            # Pure native pixels: no resize, no extra letterbox padding.
            name = f"{mod.upper()}_ROI_{j + 1:02d}_native.png"
            save_png(out / name, crop)
            entry["file"] = name
        draw_targets(annotated, gt, final, final_scores)
        save_png(out / f"{mod.upper()}_original.png", annotated)
    (out / "annotations.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
