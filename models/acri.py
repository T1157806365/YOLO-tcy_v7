"""Adaptive cross-modal region interaction. Dense queries, sparse opposite keys.
Each valid RGB location participates before top-k selection.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .geometry import box_edges, grid, sem_to_high, source_mask, visible
from .regions import ReferenceQuery, crop_packed
from .regions import acquire as acquire_thermal


def gather(x, idx):
    return x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))


class Exchange(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Linear(d * 2, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d)
        )

    def forward(self, q, kv):
        delta = self.attn(self.norm(q), kv, kv, need_weights=False)[0]
        z = q + torch.sigmoid(self.gate(torch.cat((q, delta), -1))) * delta
        return z + self.ff(z)


class ACRI(nn.Module):
    def __init__(self, c, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["dim"]
        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, d, 1, bias=False), nn.GroupNorm(8, d), nn.SiLU()
                )
                for _ in range(2)
            ]
        )
        self.initial = nn.ModuleList([nn.Conv2d(d, 1, 1) for _ in range(2)])
        self.pos = nn.Linear(2, d)
        self.exchange = nn.ModuleList(
            [
                nn.ModuleList([Exchange(d, cfg["heads"]), Exchange(d, cfg["heads"])])
                for _ in range(
                    cfg["layers"] if cfg.get("use_cross_modal_interaction", True) else 0
                )
            ]
        )
        self.pred = nn.ModuleList([nn.Linear(d, 8) for _ in range(2)])
        self.desc = nn.ModuleList([nn.Linear(d, 32) for _ in range(2)])
        for p in self.initial:
            nn.init.constant_(p.bias, -4.0)
        for p in self.pred:
            nn.init.zeros_(p.bias)
            p.bias.data[0] = -4.0
            p.bias.data[3:5] = -3.5
            p.bias.data[5:7] = -2.5

    def acquire_pair(self, p, batch, size):
        acq = acquire_thermal(batch["tir_img"], p, batch, self.cfg, size)
        rgb = crop_packed(batch["rgb_img"], p["origin"], p["extent"], size)
        native_mask = source_mask(batch, "tir", batch["tir_img"])[:, None].float()
        mask = crop_packed(native_mask, acq["origin"], acq["extent"], size).clamp(0, 1)
        return dict(**acq, rgb=rgb, tir=acq["patch"], mask=mask)

    def keys(self, score, valid, h, w):
        # Half local peaks + half spatially stratified candidates. No GT at inference.
        n = min(self.cfg["tokens"], h * w)
        m = n // 2
        score = score.masked_fill(~valid, -1e4)
        local = score.reshape(-1, 1, h, w)
        peak = local == F.max_pool2d(local, 3, 1, 1)
        first = score.masked_fill(~peak.flatten(1), -1e4).topk(m, dim=1).indices
        # 4x4 cells, one candidate each; remaining slots use other high scores.
        g = grid(h, w, score).reshape(-1, 2)
        cell = ((g * 4).long().clamp(0, 3) * g.new_tensor([1, 4]).long()).sum(-1)
        strat = torch.stack(
            [score.masked_fill(cell[None] != i, -1e4).argmax(1) for i in range(16)], 1
        )[:, : n - m]
        inds = torch.cat((first, strat), 1)
        if inds.shape[1] < n:
            inds = torch.cat((inds, score.topk(n - inds.shape[1], dim=1).indices), 1)
        best = score.argmax(1, keepdim=True)
        return torch.where(valid.gather(1, inds), inds, best.expand_as(inds))

    def forward(self, r, t, rm, tm):
        # ACRI's dense response / descriptor gradients must not cross FP16 heads.
        with torch.autocast(device_type=r.device.type, enabled=False):
            return self._forward_fp32(r.float(), t.float(), rm, tm)

    def _forward_fp32(self, r, t, rm, tm):
        h, w = r.shape[-2:]
        g = grid(h, w, r).reshape(1, -1, 2).expand(len(r), -1, -1)
        z = []
        init = []
        keys = []
        masks = [rm.flatten(1), tm.flatten(1)]
        for i, f in enumerate((r, t)):
            p = self.proj[i](f)
            a = self.initial[i](p).flatten(1).float()
            init.append(a)
            z.append(p.flatten(2).transpose(1, 2) + self.pos(g.to(p.dtype)))
            if self.cfg.get("use_cross_modal_interaction", True):
                keys.append(self.keys(a.detach(), masks[i], h, w))
        if self.cfg.get("use_cross_modal_interaction", True):
            for rblock, tblock in self.exchange:
                zr, zt = z
                z = [rblock(zr, gather(zt, keys[1])), tblock(zt, gather(zr, keys[0]))]
        out = []
        for i in range(2):
            p = self.pred[i](z[i]).float()
            center = (
                g + p[:, :, 1:3].tanh() * g.new_tensor([1 / w, 1 / h]) * 1.5
            ).clamp(0, 1)
            wh = p[:, :, 3:5].clamp(-8, 1).exp().clamp(1 / 640, 0.95)
            sigma = p[:, :, 5:7].sigmoid() * 0.30 + 0.001
            out.append(
                dict(
                    logit=p[:, :, 0],
                    initial=init[i],
                    center=center,
                    wh=wh,
                    sigma=sigma,
                    quality=p[:, :, 7],
                    desc=F.normalize(self.desc[i](z[i]).float(), dim=-1, eps=1e-4),
                    valid=masks[i],
                    grid=g,
                    hw=(h, w),
                )
            )
        return out

    def supervise(self, o, boxes, idx):
        b, n = o["logit"].shape
        h, w = o["hw"]
        g = o["grid"]
        target = torch.zeros_like(o["logit"])
        reg = []
        desc = []
        qreg = []
        for i in range(b):
            bb = boxes[idx == i]
            for box in bb:
                delta = (g[i] - box[:2]) * g.new_tensor([w, h])
                dist = delta.square().sum(-1)
                j = dist.masked_fill(~o["valid"][i], 1e9).argmin()
                t = torch.exp(-dist / (2 * 1.5**2))
                t[j] = 1.0
                target[i] = torch.maximum(target[i], t)
                e = (o["center"][i, j] - box[:2]).abs()
                sig = o["sigma"][i, j]
                reg.append(
                    10 * F.smooth_l1_loss(o["center"][i, j], box[:2], beta=0.02)
                    + F.smooth_l1_loss(
                        o["wh"][i, j].log(), box[2:].clamp_min(1e-4).log(), beta=0.2
                    )
                    + 5 * pinball(e.detach(), sig).mean()
                )
                desc.append((i, j))
                qreg.append(
                    F.binary_cross_entropy_with_logits(
                        o["quality"][i, j], torch.exp(-e.detach().norm() / 0.05)
                    )
                )

        def focal(logits):
            p = logits.sigmoid()
            l = -(
                target * (1 - p).square() * F.logsigmoid(logits)
                + (1 - target) * p.square() * F.logsigmoid(-logits)
            )
            return (l * o["valid"]).sum() / target.sum().clamp_min(1)

        zero = o["center"].sum() * 0 + o["wh"].sum() * 0 + o["sigma"].sum() * 0
        return (
            focal(o["logit"])
            + 0.5 * focal(o["initial"])
            + (torch.stack(reg).mean() if reg else zero)
            + 0.5 * (torch.stack(qreg).mean() if qreg else o["quality"].sum() * 0)
        )

    def association_loss(self, r, t, batch):
        losses = []
        for i in range(len(r["logit"])):
            rb = batch["rgb_semantic_bboxes"][batch["rgb_batch_idx"] == i]
            tb = batch["tir_bboxes"][batch["tir_batch_idx"] == i]
            if len(rb) != 1 or len(tb) != 1:
                continue
            for a, b, aa, bb in ((r, t, rb, tb), (t, r, tb, rb)):
                ia = (
                    ((a["grid"][i] - aa[0, :2]).square().sum(-1))
                    .masked_fill(~a["valid"][i], 1e9)
                    .argmin()
                )
                ib = (
                    ((b["grid"][i] - bb[0, :2]).square().sum(-1))
                    .masked_fill(~b["valid"][i], 1e9)
                    .argmin()
                )
                l = (b["desc"][i] @ a["desc"][i, ia]) / 0.1
                l = l.masked_fill(~b["valid"][i], -1e4)
                losses.append(-F.log_softmax(l, dim=0)[ib])
        return (
            torch.stack(losses).mean()
            if losses
            else (r["desc"].sum() + t["desc"].sum()) * 0
        )

    def select_regions(self, r, t, batch, epoch, training):
        cfg = self.cfg
        b, n = r["logit"].shape
        h, w = batch["rgb_img"].shape[-2:]
        dims = r["center"].new_tensor([w, h])
        c = sem_to_high(batch, r["center"])
        wh = sem_to_high(batch, r["center"], r["wh"])
        err = sem_to_high(batch, r["center"], r["sigma"])
        adaptive = cfg.get("use_adaptive_scale", True)
        complementary = cfg.get("use_complementary_selection", True)
        uncertainty = (
            cfg["uncertainty_margin"] if cfg.get("use_uncertainty", True) else 0.0
        )
        raw = (
            cfg["context"] * (wh * dims).amax(-1)
            + 2 * uncertainty * (err * dims).amax(-1)
            + 2 * cfg["margin_px"]
        )
        # Smooth clip: approaches linear inside range, preserves a gradient near bounds.
        lo = float(cfg["min_crop"])
        hi = float(min(cfg["max_crop"], h, w))
        temp = cfg["range_softness"]
        L = lo + temp * (F.softplus((raw - lo) / temp) - F.softplus((raw - hi) / temp))
        fixed_side = min(float(cfg.get("fixed_rgb_crop", 640)), h, w)
        if not adaptive:
            L = torch.full_like(L, fixed_side)
        # Candidate pool includes peaks even before quality becomes calibrated.
        score = (r["logit"].sigmoid() * r["quality"].sigmoid()).masked_fill(
            ~r["valid"], -1
        )

        n_pool = min(cfg["candidate_pool"], n)
        ids = score.topk(n_pool, 1).indices
        # Distinct candidate indices and physical crop centers. Expand the pool
        # outside the first response cluster instead of choosing its enlarged copy.
        diverse = complementary and bool(cfg.get("center_diversity", False))
        j1 = ids[:, 0]
        if diverse:
            first_c = gather(c, j1[:, None])
            first_l = L.gather(1, j1[:, None])
            sep = torch.maximum(
                first_l * cfg.get("center_sep_fraction", 0.12),
                first_l.new_full(first_l.shape, cfg.get("center_sep_px", 48.0)),
            )
            distance = ((c - first_c) * dims).norm(dim=-1)
            outside = r["valid"] & (distance >= sep)
            extra_ids = score.masked_fill(~outside, -1e4).topk(n_pool, 1).indices
            ids = torch.cat((ids, extra_ids), 1)
            n_pool = ids.shape[1]
        base_c = gather(c, ids)
        base_l = L.gather(1, ids)
        base_s = score.gather(1, ids)
        # Fine and recovery alternatives at same or different centers.
        centers = torch.cat((base_c, base_c), 1)
        recovery = (
            lo
            + (hi - lo)
            * (
                1
                - (1 - (base_l - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
                / cfg["recovery_expand"]
            )
            if adaptive
            else base_l
        )
        sides = torch.cat((base_l, recovery), 1)
        ext = sides[..., None] / dims
        orig = torch.minimum((centers - ext / 2).clamp_min(0), 1 - ext)
        # Marginal probability mass on a compact pool of response positions; no hard overlap veto.
        mass_ids = (
            r["logit"].masked_fill(~r["valid"], -1e4).topk(min(128, n), 1).indices
        )
        mass_c = gather(c, mass_ids).detach()
        mass = r["logit"].gather(1, mass_ids).detach().softmax(-1)
        inside = (
            (mass_c[:, None] >= orig.detach()[:, :, None])
            & (mass_c[:, None] <= (orig + ext).detach()[:, :, None])
        ).all(-1)
        extra = (inside & ~inside[:, 0:1]).float().mul(mass[:, None]).sum(-1)
        # Keep the second ROI useful even if all mass is already in ROI1.
        alt = (
            torch.cat((base_s, base_s), 1).detach()
            + cfg["complement_weight"] * extra
            + torch.cat((torch.zeros_like(base_s), torch.full_like(base_s, 0.02)), 1)
        )
        alt[:, 0] = -1e4
        if diverse:
            # Measure the actual window center after boundary adjustment as well
            # as the predicted target center; a different index alone is insufficient.
            crop_center = orig.detach() + ext.detach() / 2
            cd = ((crop_center - crop_center[:, :1]) * dims).norm(dim=-1)
            pd = ((centers.detach() - centers[:, :1].detach()) * dims).norm(dim=-1)
            all_ids = torch.cat((ids, ids), 1)
            valid_pool = r["valid"].gather(1, all_ids)
            distinct = valid_pool & (all_ids != j1[:, None]) & (cd > 1.0) & (pd > 1.0)
            allowed = distinct & (cd >= sep) & (pd >= sep)
            # If no candidate meets the full margin, relax it but never select
            # a duplicate center when a distinct valid alternative exists.
            allowed = torch.where(allowed.any(1, keepdim=True), allowed, distinct)
            alt = alt + cfg.get("center_diversity_weight", 0.15) * (
                1 - torch.exp(-0.5 * (cd / sep.clamp_min(1.0)).square())
            )
            # Degenerate response maps may have no distinct center at all.
            # Report this fallback instead of inventing a background target.
            alt = torch.where(
                allowed.any(1, keepdim=True), alt.masked_fill(~allowed, -1e4), alt
            )
        j2 = alt.argmax(1) if complementary else torch.ones_like(j1)
        sel = torch.stack((torch.zeros_like(j2), j2), 1)
        chosen = ids.gather(1, sel % n_pool)
        o = gather(orig, sel)
        z = gather(ext, sel)
        cc = gather(c, chosen)
        wp = gather(wh, chosen)
        # Real selected and hard candidates supervised before any GT replacement.
        losses = {
            key: []
            for key in (
                "candidate_center",
                "candidate_size",
                "candidate_quality",
                "uncertainty",
                "coverage",
                "margin",
                "compact",
                "association",
            )
        }
        if training:
            for i in range(b):
                rb = batch["rgb_bboxes"][batch["rgb_batch_idx"] == i]
                tb = batch["tir_bboxes"][batch["tir_batch_idx"] == i]
                for mod, boxes in ((r, rb), (t, tb)):
                    rgb = mod is r
                    mid = (
                        chosen[i]
                        if rgb
                        else mod["logit"][i]
                        .masked_fill(~mod["valid"][i], -1e4)
                        .topk(min(n_pool, n))
                        .indices[:2]
                    )
                    md = c[i, mid] if rgb else mod["center"][i, mid]
                    mw = wh[i, mid] if rgb else mod["wh"][i, mid]
                    me = err[i, mid] if rgb else mod["sigma"][i, mid]
                    qlog = mod["quality"][i, mid]
                    qtar = torch.zeros_like(qlog)
                    if len(boxes):
                        dist = (md[:, None] - boxes[None, :, :2]).abs()
                        nearest = dist.detach().amax(-1).argmin(1)
                        gt = boxes[nearest]
                        de = (md - gt[:, :2]).abs()
                        pos = de.detach().amax(-1) < cfg["positive_radius"]
                        if rgb:
                            rect = torch.cat((o[i], o[i] + z[i]), -1)
                            gt_edges = box_edges(gt)
                            cv = visible(gt_edges, rect)
                            margin = cfg["margin_px"] / dims
                            safe = torch.cat(
                                (gt_edges[:, :2] - margin, gt_edges[:, 2:] + margin), -1
                            ).clamp(0, 1)
                            gap = (
                                F.relu(rect[:, :2] - safe[:, :2])
                                + F.relu(safe[:, 2:] - rect[:, 2:])
                            ).sum(-1)
                            if pos.any():
                                losses["coverage"].append((1 - cv[pos]).mean())
                                losses["margin"].append((gap[pos] * 10).mean())
                                losses["compact"].append(
                                    (
                                        (gap[pos].detach() < 1e-4).float()
                                        * (z[i, pos, 0] * w / hi).square()
                                    ).mean()
                                )
                            # Location-quality target uses the base crop so duplicate fine/recovery
                            # hypotheses at one center do not impose contradictory quality labels.
                            base_z = L[i, mid, None] / dims
                            base_o = torch.minimum(
                                (md - base_z / 2).clamp_min(0), 1 - base_z
                            )
                            base_cov = visible(
                                gt_edges, torch.cat((base_o, base_o + base_z), -1)
                            )
                            qtar = (
                                base_cov.detach()
                                * torch.exp(-de.detach().norm(dim=-1) / 0.05)
                            ) * pos
                        else:
                            qtar = torch.exp(-de.detach().norm(dim=-1) / 0.05) * pos
                        if pos.any():
                            losses["candidate_center"].append(
                                F.smooth_l1_loss(
                                    md[pos] * 10, gt[pos, :2] * 10, beta=0.1
                                )
                            )
                            losses["candidate_size"].append(
                                F.smooth_l1_loss(
                                    mw[pos].clamp_min(1e-5).log(),
                                    gt[pos, 2:].clamp_min(1e-5).log(),
                                    beta=0.2,
                                )
                            )
                            losses["uncertainty"].append(
                                pinball(de[pos].detach(), me[pos]).mean() * 10
                            )
                            if rgb and len(rb) == len(tb) == 1:
                                target = (
                                    ((t["grid"][i] - tb[0, :2]).square().sum(-1))
                                    .masked_fill(~t["valid"][i], 1e9)
                                    .argmin()
                                )
                                logits = (
                                    r["desc"][i, mid[pos]] @ t["desc"][i].T
                                ) / 0.15 + F.logsigmoid(t["logit"][i])[None]
                                logits = logits.masked_fill(~t["valid"][i][None], -1e4)
                                losses["association"].append(
                                    -logits.log_softmax(-1)[:, target].mean()
                                )
                    losses["candidate_quality"].append(
                        F.binary_cross_entropy_with_logits(qlog, qtar.detach())
                    )
        zero = (r["quality"].sum() + t["quality"].sum() + L.sum()) * 0
        aux = {key: torch.stack(v).mean() if v else zero for key, v in losses.items()}
        o, z, cc, wp = [x.detach().clone() for x in (o, z, cc, wp)]
        desc = gather(r["desc"], chosen).detach().clone()
        assisted = torch.zeros_like(chosen, dtype=torch.bool)
        prob = (
            cfg["assist_prob"] * max(0.0, 1 - epoch / max(cfg["assist_epochs"], 1))
            if training and cfg.get("use_gt_assist", True)
            else 0.0
        )
        if prob > 0:
            for i in range(b):
                gt = batch["rgb_bboxes"][batch["rgb_batch_idx"] == i]
                if len(gt) == 1 and torch.rand((), device=o.device) < prob:
                    bb = gt[0]
                    side = (
                        (
                            (bb[2:] * dims).amax() * cfg["context"]
                            + 2 * cfg["margin_px"]
                        ).clamp(lo, hi)
                        if adaptive
                        else dims.new_tensor(fixed_side)
                    )
                    ex = side / dims
                    center = bb[:2] + (torch.rand(2, device=o.device) - 0.5) * ex * 0.2
                    z[i, 1] = ex
                    o[i, 1] = torch.minimum((center - ex / 2).clamp_min(0), 1 - ex)
                    cc[i, 1] = bb[:2]
                    wp[i, 1] = bb[2:]
                    assisted[i, 1] = True
                    sem = batch["rgb_semantic_bboxes"][batch["rgb_batch_idx"] == i][
                        0, :2
                    ]
                    ix = ((r["grid"][i] - sem).square().sum(-1)).argmin()
                    desc[i, 1] = r["desc"][i, ix].detach()
        anchor = ((cc - o) / z).clamp(0.01, 0.99)
        return dict(
            origin=o,
            extent=z,
            anchor=anchor,
            assisted=assisted,
            aux=aux,
            selected_index=chosen.detach(),
        ), ReferenceQuery(desc, wp)


def pinball(residual, prediction, tau=0.9):
    e = residual - prediction
    return torch.maximum(tau * e, (tau - 1) * e)
