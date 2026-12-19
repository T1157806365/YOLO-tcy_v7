from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
import torch
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou


def postprocess_predictions(preds, conf_thres, max_det):
    """Filter the YOLO26 end-to-end predictions before merging the two views."""
    if isinstance(preds, (tuple, list)):
        preds = preds[0]
    if not torch.is_tensor(preds) or preds.ndim != 3 or preds.shape[-1] != 6:
        raise ValueError("Expected YOLO26 end-to-end output [N, detections, 6]")
    results = []
    for pred in preds:
        pred = pred[pred[:, 4] >= float(conf_thres)]
        order = torch.argsort(pred[:, 4], descending=True)[: int(max_det)]
        pred = pred[order]
        results.append(dict(bboxes=pred[:, :4], conf=pred[:, 4], cls=pred[:, 5]))
    return results


def match_predictions(
    pred_classes: torch.Tensor,
    true_classes: torch.Tensor,
    iou: torch.Tensor,
    iouv: torch.Tensor,
):
    correct = np.zeros(
        (pred_classes.shape[0], iouv.shape[0]),
        dtype=bool,
    )

    if pred_classes.numel() == 0 or true_classes.numel() == 0:
        return torch.from_numpy(correct)

    correct_class = true_classes[:, None] == pred_classes[None, :]
    iou = iou * correct_class
    iou_np = iou.detach().cpu().numpy()

    for threshold_index, threshold in enumerate(iouv.detach().cpu().tolist()):
        matches = np.array(np.nonzero(iou_np >= threshold)).T

        if matches.shape[0] == 0:
            continue

        if matches.shape[0] > 1:
            matches = matches[
                iou_np[
                    matches[:, 0],
                    matches[:, 1],
                ].argsort()[::-1]
            ]
            matches = matches[
                np.unique(
                    matches[:, 1],
                    return_index=True,
                )[1]
            ]
            matches = matches[
                np.unique(
                    matches[:, 0],
                    return_index=True,
                )[1]
            ]

        correct[
            matches[:, 1].astype(int),
            threshold_index,
        ] = True

    return torch.from_numpy(correct)


def prepare_semantic_ground_truth(batch: Dict, sample_index: int):
    """Final detector coordinates are RGB-semantic coordinates."""
    mask = batch["rgb_batch_idx"] == int(sample_index)

    cls = batch["rgb_cls"][mask].squeeze(-1)
    boxes = batch["rgb_semantic_bboxes"][mask]

    h = int(batch["rgb_semantic_img"].shape[2])
    w = int(batch["rgb_semantic_img"].shape[3])

    if boxes.shape[0] > 0:
        boxes = ops.xywh2xyxy(boxes)
        scale = torch.tensor(
            [w, h, w, h],
            device=boxes.device,
            dtype=boxes.dtype,
        )
        boxes = boxes * scale

    return {
        "cls": cls,
        "bboxes": boxes,
    }


def process_single_image(pred: Dict, gt: Dict, iouv: torch.Tensor):
    pred_cls = pred["cls"]
    pred_boxes = pred["bboxes"]
    gt_cls = gt["cls"]
    gt_boxes = gt["bboxes"]

    if pred_cls.shape[0] == 0:
        return np.zeros((0, len(iouv)), dtype=bool)

    if gt_cls.shape[0] == 0:
        return np.zeros(
            (pred_cls.shape[0], len(iouv)),
            dtype=bool,
        )

    iou = box_iou(gt_boxes, pred_boxes)

    return (
        match_predictions(
            pred_classes=pred_cls,
            true_classes=gt_cls,
            iou=iou,
            iouv=iouv,
        )
        .cpu()
        .numpy()
    )


def tensor_to_bgr(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    image = (image * 255.0).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
