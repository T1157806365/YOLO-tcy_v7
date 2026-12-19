from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .geometry import grid, pair_gt, sample, source_mask, square_context


@dataclass(frozen=True)
class ReferenceQuery:
    """Descriptor and estimated target size in normalized RGB high coordinates."""

    descriptor: torch.Tensor
    target_wh: torch.Tensor


@dataclass(frozen=True)
class SemanticField:
    """Global TIR semantic observations, usable independently of ACRI's ROI selector."""

    desc: torch.Tensor
    logit: torch.Tensor
    quality: torch.Tensor
    valid: torch.Tensor
    grid: torch.Tensor
    hw: tuple
    center: torch.Tensor
    wh: torch.Tensor
    sigma: torch.Tensor

    @classmethod
    def from_mapping(cls, t):
        return cls(**{key: t[key] for key in cls.__dataclass_fields__})


@dataclass(frozen=True)
class PriorSettings:
    hypotheses: int
    peak_radius: int
    context: float
    uncertainty_margin: float

    @classmethod
    def from_config(cls, cfg):
        values = {key: cfg[key] for key in cls.__dataclass_fields__}
        if not cfg.get("use_uncertainty", True):
            values["uncertainty_margin"] = 0.0
        return cls(**values)


def _gather(x, idx):
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


def build_prior(z, query, t, cfg):
    desc = query.descriptor
    wp = query.target_wh
    match = (
        torch.einsum("bkd,bnd->bkn", desc, t.desc.detach()) / 0.15
        + F.logsigmoid(t.logit.detach())[:, None]
        + 0.5 * F.logsigmoid(t.quality.detach())[:, None]
    )
    match = match.masked_fill(~t.valid[:, None], -1e4)
    work = match.clone()
    hh, ww = t.hw
    g = t.grid
    hc = []
    hw = []
    he = []
    for _ in range(cfg.hypotheses):
        idx = work.argmax(-1)
        peak = _gather(g, idx)
        dist = (g[:, None] - peak[:, :, None]).abs() * g.new_tensor([ww, hh])
        local = (dist.amax(-1) <= cfg.peak_radius) & t.valid[:, None]
        p = match.masked_fill(~local, -1e4).softmax(-1)
        hc.append(torch.einsum("bkn,bnd->bkd", p, t.center.detach()))
        hw.append(
            torch.einsum("bkn,bnd->bkd", p, t.wh.detach().clamp_min(1e-5).log()).exp()
        )
        he.append(torch.einsum("bkn,bnd->bkd", p, t.sigma.detach()))
        work = work.masked_fill(dist.amax(-1) <= cfg.peak_radius * 2, -1e4)
    hc = torch.stack(hc, 2)
    hw = torch.stack(hw, 2)
    he = torch.stack(he, 2)
    spread = (cfg.context * hw + 2 * cfg.uncertainty_margin * he).clamp(0.02, 1.0)
    tc = hc[:, :, 0]
    scales = (z[:, :, None] * hw / wp[:, :, None].clamp_min(1e-5)).clamp(0.025, 1.5)
    conf = t.logit.detach().sigmoid().amax(-1)[:, None, None]
    prior = (conf * scales[:, :, 0] + (1 - conf) * z).clamp(0.025, 1.2)
    prob = match.softmax(-1)
    return dict(
        prior=prior,
        tir_prob=prob,
        tir_center=tc,
        tir_search_extent=spread[:, :, 0],
        hyp_center=hc,
        hyp_extent=spread,
    )


@torch.no_grad()
def paired_assist(p, query, thermal_field, batch):
    """Reuse the existing RGB ROI2 GT-assist mask, without adding new sampling.
    If exactly one valid RGB/TIR pair exists, give that already-assisted RGB
    proposal a corresponding thermal crop during the same early training phase.
    All other proposals use predicted correspondence. No extra GT use in eval.
    """
    r, t, ok = pair_gt(batch)
    mask = p["assisted"] & ok[:, None]
    if not bool(mask.any()):
        return p, mask
    out = dict(p)
    center = t[:, None, :2].expand_as(p["tir_center"])
    wh = t[:, None, 2:].expand_as(p["tir_center"])
    scale = (p["extent"] * wh / query.target_wh.clamp_min(1e-5)).clamp(0.025, 1.2)
    spread = (4 * wh).clamp(0.02, 1.0)
    d = (thermal_field.grid[:, None] - center[:, :, None]) * center.new_tensor(
        [thermal_field.hw[1], thermal_field.hw[0]]
    )
    prob = (
        (-d.square().sum(-1) / 4.5)
        .masked_fill(~thermal_field.valid[:, None], -1e4)
        .softmax(-1)
    )
    values = dict(
        tir_center=center,
        prior=scale,
        tir_search_extent=spread,
        tir_prob=prob,
        hyp_center=center[:, :, None].expand_as(p["hyp_center"]),
        hyp_extent=spread[:, :, None].expand_as(p["hyp_extent"]),
    )
    for key, v in values.items():
        sel = mask.reshape(*mask.shape, *([1] * (v.ndim - mask.ndim)))
        out[key] = torch.where(sel, v, p[key])
    return out, mask


def square(center, scale, anchor, batch, p, m):
    b, k = p["origin"].shape[:2]
    return square_context(
        center.reshape(b, k, 2),
        scale.reshape(b, k, 2),
        anchor.reshape(b, k, 2),
        batch["tir_img"].shape[-2:],
        p["origin"] + p["extent"] / 2,
        m.get("tir_duplicate_iou", 0.85),
        m.get("tir_context_fraction", 0.20),
        m.get("tir_min_context_px", 12.0),
    )


def crop_packed(feat, origin, extent, out_side):
    b, k = origin.shape[:2]
    u = grid(out_side, out_side, feat)[None, None]
    q = origin[:, :, None, None] + u * extent[:, :, None, None]
    x = sample(feat, q.reshape(b, k * out_side, out_side, 2))
    return (
        x.reshape(b, feat.shape[1], k, out_side, out_side)
        .permute(0, 2, 1, 3, 4)
        .reshape(b * k, feat.shape[1], out_side, out_side)
        .to(feat.dtype)
    )


def acquire(feature, p, batch, m, out_side):
    a = m
    o, z = square(p["tir_center"], p["prior"], p["anchor"], batch, p, m)
    if not a.get("use_adaptive_scale", True):
        # Keep the predicted square center; replace only its side length.
        h, w = batch["tir_img"].shape[-2:]
        dims = p["tir_center"].new_tensor([w, h])
        side = min(float(a.get("fixed_tir_crop", 224)), h, w)
        mid = o + z / 2
        z = (dims.new_full((1, 1, 1), side) / dims).expand_as(p["tir_center"])
        o = mid - z / 2
    # Conservative padding, without moving the predicted window center.
    mid = o + z / 2
    z = z * (a["prior_expand"] if a.get("use_adaptive_scale", True) else 1.0)
    o = mid - z / 2
    feat_mask = source_mask(batch, "tir", feature)[:, None].to(feature.dtype)
    source = feature * feat_mask
    patch = crop_packed(source, o, z, out_side)
    return dict(origin=o, extent=z, patch=patch)
