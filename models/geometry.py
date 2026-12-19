"""New geometry; labels use normalized pixel-edge coordinates (YOLO convention).
All grid_sample calls use align_corners=False, including the feature grids.
"""

import torch
import torch.nn.functional as F


def grid(h, w, ref):
    y = (torch.arange(h, device=ref.device, dtype=torch.float32) + 0.5) / h
    x = (torch.arange(w, device=ref.device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1)


def sample(img, xy, padding="zeros"):
    return F.grid_sample(
        img.float(),
        xy.float() * 2 - 1,
        mode="bilinear",
        padding_mode=padding,
        align_corners=False,
    )


def square_context(
    center,
    scale,
    anchor,
    hw,
    rgb_centers,
    duplicate_iou=0.85,
    context_fraction=0.20,
    min_context_px=12.0,
):
    """Square acquisition windows enclosing the original affine footprint.
    Inputs center/scale/anchor [B,K,2] in normalized TIR/RGB-local coordinates.
    The second square is shifted into complementary context only when the
    two square windows nearly duplicate. The original affine map is unchanged.
    Padding is allowed at image edges: never clip a square into a rectangle.
    """
    dims = center.new_tensor([hw[1], hw[0]])
    footprint_o = center - anchor * scale
    midpoint = footprint_o + scale / 2
    side = (scale * dims).amax(-1, keepdim=True).clamp_min(1.0)
    extent = side / dims
    origin = midpoint - extent / 2
    if center.shape[1] != 2:
        raise ValueError("square_context expects Top-2")
    rect = torch.cat((origin, origin + extent), -1)
    overlap = iou(rect[:, 0], rect[:, 1]).detach()
    same = ((midpoint[:, 1] - midpoint[:, 0]) * dims).norm(dim=-1).detach() < 1.0
    expand = ((overlap >= duplicate_iou) | same).to(side.dtype)[:, None]
    # Offset follows the RGB crop-center displacement, not the TIR target anchor.
    direction = (rgb_centers[:, 1] - rgb_centers[:, 0]).detach()
    den = direction.abs().amax(-1, keepdim=True)
    default = torch.zeros_like(direction)
    default[:, 0] = 1.0
    direction = torch.where(den > 1e-6, direction / den.clamp_min(1e-6), default)
    # Never shift the second context toward the first square center.
    displacement = ((midpoint[:, 1] - midpoint[:, 0]) * dims).detach()
    direction = torch.where(
        (direction * displacement).sum(-1, keepdim=True) < 0, -direction, direction
    )
    extra = expand * torch.maximum(
        side[:, 1] * context_fraction, side.new_full(side[:, 1].shape, min_context_px)
    )
    second_extent = (side[:, 1] + extra) / dims
    second_mid = midpoint[:, 1] + direction * (extra / 2) / dims
    origin = torch.stack((origin[:, 0], second_mid - second_extent / 2), 1)
    extent = torch.stack((extent[:, 0], second_extent), 1)
    return origin, extent


def meta(metas, ref):
    ratios = []
    pads = []
    for m in metas:
        r = m["ratio"]
        r = [r, r] if isinstance(r, (int, float)) else list(r)
        ratios.append(r)
        pads.append(m["pad"])
    return ref.new_tensor(ratios), ref.new_tensor(pads)


def sem_to_high(batch, xy, wh=None):
    rh, ph = meta(batch["rgb_ratio_pad"], xy)
    rs, ps = meta(batch["rgb_semantic_ratio_pad"], xy)
    hs, ws = batch["rgb_semantic_img"].shape[-2:]
    hh, ww = batch["rgb_img"].shape[-2:]
    sem = xy.new_tensor([ws, hs])
    high = xy.new_tensor([ww, hh])
    if wh is not None:
        return wh * sem * rh[:, None] / rs[:, None] / high
    return ((xy * sem - ps[:, None]) / rs[:, None] * rh[:, None] + ph[:, None]) / high


def high_to_sem(batch, xy, index):
    rh, ph = meta(batch["rgb_ratio_pad"], xy)
    rs, ps = meta(batch["rgb_semantic_ratio_pad"], xy)
    hs, ws = batch["rgb_semantic_img"].shape[-2:]
    hh, ww = batch["rgb_img"].shape[-2:]
    return (
        (xy * xy.new_tensor([ww, hh]) - ph[index]) / rh[index] * rs[index] + ps[index]
    ) / xy.new_tensor([ws, hs])


def box_edges(box):
    return torch.cat(
        (box[..., :2] - box[..., 2:] / 2, box[..., :2] + box[..., 2:] / 2), -1
    )


def xywh(edges):
    return torch.cat(
        ((edges[..., :2] + edges[..., 2:]) / 2, edges[..., 2:] - edges[..., :2]), -1
    )


def iou(a, b):
    inter = (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )
    union = (
        (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
        + (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
        - inter
    )
    v = inter / union.clamp_min(1e-8)
    return v


def visible(box, rect):
    lo = torch.maximum(box[..., :2], rect[..., :2])
    hi = torch.minimum(box[..., 2:], rect[..., 2:])
    return (hi - lo).clamp_min(0).prod(-1) / (box[..., 2:] - box[..., :2]).clamp_min(
        1e-8
    ).prod(-1)


def source_mask(batch, modality, ref):
    """Mask padded letterbox pixels, downsampled to feature shape."""
    if modality == "tir":
        metas = batch["tir_ratio_pad"]
        orig = batch["tir_ori_shape"]
        hw = batch["tir_img"].shape[-2:]
    else:
        metas = batch["rgb_semantic_ratio_pad"]
        orig = batch["rgb_ori_shape"]
        hw = batch["rgb_semantic_img"].shape[-2:]
    r, p = meta(metas, ref.float())
    sizes = ref.new_tensor([[w, h] for h, w in orig]).float() * r
    dims = ref.new_tensor([hw[1], hw[0]]).float()
    g = grid(*ref.shape[-2:], ref)[None] * dims
    return (
        (g >= p[:, None, None]) & (g < p[:, None, None] + sizes[:, None, None])
    ).all(-1)


def local_labels(batch, origin, extent, min_visible=0.6):
    """origin, extent: [B,K,2] in RGB high letterbox normalized edge coords."""
    b, k, _ = origin.shape
    boxes = []
    classes = []
    indices = []
    for i in range(b):
        mask = batch["rgb_batch_idx"] == i
        bb = batch["rgb_bboxes"][mask]
        cc = batch["rgb_cls"][mask]
        e = box_edges(bb)
        for j in range(k):
            o = origin[i, j]
            z = extent[i, j]
            loc = (e - torch.cat((o, o))) / torch.cat((z, z))
            clip = loc.clamp(0, 1)
            keep = (visible(loc, loc.new_tensor([0, 0, 1, 1])) >= min_visible) & (
                (clip[:, 2:] - clip[:, :2]) > 0
            ).all(-1)
            if keep.any():
                boxes.append(xywh(clip[keep]))
                classes.append(cc[keep])
                indices.append(
                    torch.full(
                        (int(keep.sum()),),
                        i * k + j,
                        device=bb.device,
                        dtype=torch.long,
                    )
                )
    ref = batch["rgb_bboxes"]
    idx = batch["rgb_batch_idx"]
    return {
        "rgb_bboxes": torch.cat(boxes) if boxes else ref.new_zeros((0, 4)),
        "rgb_cls": torch.cat(classes)
        if classes
        else batch["rgb_cls"].new_zeros((0, 1)),
        "rgb_batch_idx": torch.cat(indices)
        if indices
        else idx.new_zeros((0,), dtype=torch.long),
    }


def pair_gt(batch):
    """Only unambiguous one-to-one pairs receive cross-modal geometry supervision."""
    b = len(batch["rgb_img"])
    ref = batch["rgb_bboxes"]
    r = ref.new_zeros((b, 4))
    t = r.clone()
    valid = torch.zeros(b, device=ref.device, dtype=torch.bool)
    for i in range(b):
        rb = batch["rgb_bboxes"][batch["rgb_batch_idx"] == i]
        tb = batch["tir_bboxes"][batch["tir_batch_idx"] == i]
        if len(rb) == len(tb) == 1 and (rb[:, 2:] > 0).all() and (tb[:, 2:] > 0).all():
            r[i] = rb[0]
            t[i] = tb[0]
            valid[i] = True
    return r, t, valid


@torch.no_grad()
def local_pair_boxes(batch, p, so, sz, min_visible):
    r, t, ok = pair_gt(batch)
    b, k = p["origin"].shape[:2]
    o = p["origin"].reshape(-1, 2).float()
    z = p["extent"].reshape(-1, 2).float()
    r = box_edges(r).repeat_interleave(k, 0)
    t = box_edges(t).repeat_interleave(k, 0)
    rr = (r - torch.cat((o, o), -1)) / torch.cat((z, z), -1).clamp_min(1e-6)
    tt = (t - torch.cat((so, so), -1)) / torch.cat((sz, sz), -1).clamp_min(1e-6)
    unit = rr.new_tensor([0, 0, 1, 1])
    eligible = (
        ok.repeat_interleave(k)
        & (visible(rr, unit) >= min_visible)
        & (visible(tt, unit) >= min_visible)
    )
    return rr, tt, eligible
