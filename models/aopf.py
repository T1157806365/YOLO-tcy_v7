"""Full AOPF. Each RGB head routes independently across the shared thermal pyramid."""

import os
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .geometry import meta

LEVELS = ("p3", "p4", "p5")
DIAGNOSTICS = (
    "aopf_no_metadata",
    "aopf_shuffled_metadata",
    "aopf_same_level",
    "aopf_uniform_route",
)
MODES = ("full", "rgb_only", "resize_add", "shuffled_tir", *DIAGNOSTICS)


@torch.no_grad()
def sampling_metadata(batch, p, sz, local_size):
    """Nominal retained samples per whole ROI axis, ordered (x,y).
    min(loader ROI span, original ROI span, local input size).
    Padding is handled by spatial masks rather than changing sampling pitch.
    """
    b, k = p["extent"].shape[:2]
    ref = sz.detach().float()

    def estimate(key, mkey, extent):
        h, w = batch[key].shape[-2:]
        ratio, _ = meta(batch[mkey], ref)
        ratio = ratio.repeat_interleave(k, 0)
        span = extent.detach().reshape(b * k, 2).float() * ref.new_tensor([w, h])
        if (
            ratio.shape != span.shape
            or not torch.isfinite(ratio).all()
            or not (ratio > 0).all()
            or not torch.isfinite(span).all()
            or not (span > 0).all()
        ):
            raise ValueError(
                "AOPF requires finite positive ROI spans and letterbox ratios"
            )
        native = span / ratio
        return torch.minimum(span, native).clamp(min=1.0, max=float(local_size))

    return {
        "rgb": estimate("rgb_img", "rgb_ratio_pad", p["extent"]),
        "tir": estimate("tir_img", "tir_ratio_pad", sz),
    }


def distribution(logit, mask):
    """B,G,K,H,W; fractional validity, exactly zero invalid/all-empty mass."""
    a = (logit + mask.clamp_min(1e-8).log()).masked_fill(mask <= 1e-6, -1e4).softmax(
        2
    ) * (mask > 1e-6)
    return a / a.sum(2, keepdim=True).clamp_min(1e-8)


def occupancy(box, hw):
    h, w = hw
    x = torch.arange(w, device=box.device, dtype=torch.float32) / w
    y = torch.arange(h, device=box.device, dtype=torch.float32) / h
    xx = (
        torch.minimum(x[None] + 1 / w, box[:, 2:3])
        - torch.maximum(x[None], box[:, 0:1])
    ).clamp(0, 1 / w) * w
    yy = (
        torch.minimum(y[None] + 1 / h, box[:, 3:4])
        - torch.maximum(y[None], box[:, 1:2])
    ).clamp(0, 1 / h) * h
    return yy[:, None, :, None] * xx[:, None, None, :]


class _FixedCandidateGrid(torch.autograd.Function):
    """Fixed, axis-separable AOPF grids only. Native forward, transpose in backward."""

    @staticmethod
    def forward(ctx, x, grid, k, h, w):
        if grid.requires_grad:
            raise RuntimeError("AOPF fixed sampler cannot differentiate learned grid coordinates")
        # Every ROI uses the same K regular grids. Keep only the two axes.
        g = grid[0].reshape(k, h, w, 2)
        ctx.save_for_backward(g[:, 0, :, 0].clone(), g[:, :, 0, 1].clone())
        ctx.dims = (*x.shape, k, h, w)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=False).reshape(x.shape[0], x.shape[1], k, h, w)

    @staticmethod
    def backward(ctx, grad):
        b, c, hs, ws, k, h, w = ctx.dims
        gx, gy = ctx.saved_tensors

        def weights(axis, size):
            # Inverse of the align_corners=False mapping. Ignore out-of-bounds taps.
            u = ((axis + 1) * size - 1) * 0.5
            pixels = torch.arange(size, dtype=axis.dtype, device=axis.device)
            return (1 - (u[..., None] - pixels).abs()).clamp_min(0)

        with torch.autocast(device_type=grad.device.type, enabled=False):
            wx, wy = weights(gx, ws), weights(gy, hs)
            # For each offset j, dX_j = Wy_j.T @ dY_j @ Wx_j.
            # Group BC rows per offset. No scatter or accumulation into shared addresses.
            dy = grad.permute(2, 0, 1, 3, 4).reshape(k, b*c*h, w)
            tmp = torch.bmm(dy, wx)
            del dy
            cols = tmp.reshape(k, b*c, h, ws).transpose(1, 2).reshape(k, h, b*c*ws)
            del tmp
            dx = torch.bmm(wy.transpose(1, 2), cols)
            del cols
            grad_x = dx.reshape(k, hs, b, c, ws).sum(0).permute(1, 2, 0, 3).contiguous()
        return grad_x, None, None, None, None


def sample_candidates(x, hw, radius):
    """B,C,Hs,Ws -> B,C,K,Hq,Wq; source-grid offsets, cell centers.
    Same-grid integer offsets are exact; cross-grid bilinear with zero padding.
    """
    b, c, hs, ws = x.shape
    h, w = hw
    if (h, w) == (hs, ws):
        p = F.pad(x, (radius,) * 4)
        return torch.stack(
            [
                p[..., radius + dy : radius + dy + h, radius + dx : radius + dx + w]
                for dy in range(-radius, radius + 1)
                for dx in range(-radius, radius + 1)
            ],
            2,
        )
    yy = (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) * 2 / h - 1
    xx = (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) * 2 / w - 1
    y, xg = torch.meshgrid(yy, xx, indexing="ij")
    base = torch.stack((xg, y), -1)
    offset = x.new_tensor(
        [
            (2 * dx / ws, 2 * dy / hs)
            for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
        ]
    )
    k = len(offset)
    grid = (
        (base[None] + offset[:, None, None])
        .reshape(1, k * h, w, 2)
        .expand(b, -1, -1, -1)
    )
    if (torch.is_grad_enabled() and x.requires_grad
            and torch.are_deterministic_algorithms_enabled()
            and os.environ.get("V7_STRICT_REPRO") == "1"):
        return _FixedCandidateGrid.apply(x, grid, k, h, w)
    return F.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).reshape(b, c, k, h, w)


def masked_route(logits, valid, dim=1):
    # Independent routes per head, shape [B,G,3,H,W].
    # Mask all unavailable sources before normalization, including empty receivers.
    a = logits.masked_fill(~valid, -1e4).softmax(dim) * valid
    return a / a.sum(dim, keepdim=True).clamp_min(1e-8)


class AOPF(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.cfg = cfg
        self.diagnostic_mode = "full"
        self.channels = tuple(channels)
        self.g = cfg["heads"]
        self.d = cfg["key_dim"] // self.g
        self.v = self.cfg["value_dim"]
        qd = self.g * self.d
        if len(channels) != 3:
            raise ValueError("AOPF requires exactly three pyramid levels")
        nr = 3 * self.g
        self.query = nn.ModuleDict()
        self.key = nn.ModuleDict()
        self.value = nn.ModuleDict()
        self.output = nn.ModuleDict()
        self.route_content = nn.ModuleDict()
        self.route_metadata = nn.ModuleDict()
        for l, c in zip(LEVELS, channels):
            self.query[l] = nn.Conv2d(c, qd, 1, bias=False)
            self.key[l] = nn.Conv2d(c, qd, 1, bias=False)
            self.value[l] = nn.Conv2d(c, self.v, 1, bias=False)
            self.output[l] = nn.Conv2d(self.v, c, 1, bias=False)
            with torch.no_grad():
                self.key[l].weight.copy_(self.query[l].weight)
            if self.cfg["use_content"]:
                # Grouped 1x1: each independent router sees only its own query head.
                self.route_content[l] = nn.Conv2d(qd, nr, 1, groups=self.g, bias=True)
                nn.init.zeros_(self.route_content[l].weight)
                nn.init.zeros_(self.route_content[l].bias)
            if self.cfg["use_native_sampling"]:
                self.route_metadata[l] = nn.Linear(2, nr, bias=False)
                nn.init.zeros_(self.route_metadata[l].weight)

    def _search(self, l, k):
        return (
            (self.cfg[l]["radius"], self.cfg[l]["spatial_sigma"])
            if l == k
            else (self.cfg["cross_level_radius"], self.cfg["cross_level_sigma"])
        )

    def _chunk(self, rs, ts, rms, tms, logrho, mode):
        b = rs[0].shape[0]
        g = self.g
        d = self.d
        v = self.v
        updates = []
        diagnostics = []
        with torch.autocast(device_type=rs[0].device.type, enabled=False):
            rs = [x.float() for x in rs]
            ts = [x.float() for x in ts]
            rms = [x.float() for x in rms]
            tms = [x.float() for x in tms]
            bank = [
                (self.key[k](t * tm), self.value[k](t * tm), tm)
                for k, t, tm in zip(LEVELS, ts, tms)
            ]
            for l, r, rm in zip(LEVELS, rs, rms):
                h, w = r.shape[-2:]
                q0 = self.query[l](r * rm)
                q = F.normalize(q0.reshape(b, g, d, h, w), dim=2, eps=1e-4)
                local = []
                evidence = []
                available = []
                As = []
                Us = []
                Ps = []
                Ms = []
                for k, (key, val, tm) in zip(LEVELS, bank):
                    rad, sigma = self._search(l, k)
                    n = (2 * rad + 1) ** 2
                    # Linear interpolation of masked key/value and validity at identical coordinates.
                    ks = sample_candidates(key, (h, w), rad).reshape(b, g, d, n, h, w)
                    m = sample_candidates(tm, (h, w), rad).clamp(0, 1)
                    ks = F.normalize(ks, dim=2, eps=1e-4)
                    score = (q[:, :, :, None] * ks).sum(2) / self.cfg["temperature"]
                    off = score.new_tensor(
                        [
                            (dy, dx)
                            for dy in range(-rad, rad + 1)
                            for dx in range(-rad, rad + 1)
                        ]
                    )
                    prior = (-off.square().sum(1) / (2 * sigma * sigma)).view(
                        1, 1, n, 1, 1
                    )
                    p = distribution(prior.expand_as(score), m)
                    a = distribution(score + prior, m)
                    # Prior-normalized log evidence: does not reward a larger token count.
                    ev = torch.logsumexp(score + p.clamp_min(1e-30).log(), dim=2)
                    # Preserve head-specific match evidence in the Full version.
                    ok = (m[:, 0] > 1e-6).any(1)
                    if mode == "aopf_same_level" and k != l:
                        ok = torch.zeros_like(ok)
                    evidence.append(ev)
                    available.append(ok)
                    vs = sample_candidates(val, (h, w), rad).reshape(
                        b, g, v // g, n, h, w
                    )
                    local.append((a[:, :, None] * vs).sum(3).reshape(b, v, h, w))
                    with torch.no_grad():
                        As.append(a.detach())
                        Ps.append(p.detach())
                        Us.append(distribution(torch.zeros_like(score), m))
                        Ms.append(m.detach())
                valid = torch.stack(available, 1) & (rm > 1e-6)
                # [B,G,S,H,W] where S=3 TIR source levels, independent softmax per head.
                logits = q.new_zeros(b, g, 3, h, w)
                if mode != "aopf_uniform_route":
                    if self.cfg["use_content"]:
                        logits = logits + self.route_content[l](
                            q.reshape(b, g * d, h, w)
                        ).reshape(b, g, 3, h, w)
                    if self.cfg["use_native_sampling"] and mode != "aopf_no_metadata":
                        logits = logits + self.route_metadata[l](
                            logrho.float()
                        ).reshape(b, g, 3, 1, 1)
                    if self.cfg["use_match_evidence"]:
                        logits = logits + torch.stack(evidence, 2)
                route = masked_route(
                    logits / self.cfg["routing_temperature"], valid[:, None], dim=2
                )
                # Weight each head's value block independently before channel projection.
                mixed = sum(
                    route[:, :, i, None] * x.reshape(b, g, v // g, h, w)
                    for i, x in enumerate(local)
                )
                z = self.output[l](mixed.reshape(b, v, h, w)) * rm
                with torch.no_grad():
                    ref = masked_route(torch.zeros_like(route), valid[:, None], dim=2)
                    a = torch.cat(
                        [x * route[:, :, i : i + 1] for i, x in enumerate(As)], 2
                    )
                    u = torch.cat(
                        [x * ref[:, :, i : i + 1] for i, x in enumerate(Us)], 2
                    )
                    p = torch.cat(
                        [x * ref[:, :, i : i + 1] for i, x in enumerate(Ps)], 2
                    )
                updates.append(z)
                with torch.no_grad():
                    # Joint mass across source level + offset. Reference weights available
                    # source levels equally for each head, not according to token count.
                    m = torch.cat(
                        [x * (valid[:, i : i + 1, None]) for i, x in enumerate(Ms)], 2
                    )
                    diagnostics.extend(
                        (a.half(), u.half(), p.half(), (m > 1e-6), route.detach())
                    )
        return tuple(updates + diagnostics)

    def forward(
        self,
        rf,
        tf,
        indices,
        tir_mask,
        rgb_mask=None,
        rois_per_image=2,
        metadata=None,
    ):
        mode = self.diagnostic_mode
        if mode not in MODES or (self.training and mode != "full"):
            raise ValueError("Invalid AOPF diagnostic mode")
        if metadata is None or rgb_mask is None or len(indices) != 3:
            raise ValueError("AOPF requires paired ROI metadata and masks, P345")
        rs = [rf[i] for i in indices]
        ts = [tf[i] for i in indices]
        b = len(rs[0])
        rmeta = metadata["rgb"]
        tmeta = metadata["tir"]
        if (
            rmeta.shape != (b, 2)
            or tmeta.shape != (b, 2)
            or not torch.isfinite(rmeta).all()
            or not torch.isfinite(tmeta).all()
            or not (rmeta > 0).all()
            or not (tmeta > 0).all()
        ):
            raise ValueError("Invalid sampling metadata")
        for r, t, c in zip(rs, ts, self.channels):
            if r.shape != t.shape or r.shape[:2] != (b, c):
                raise ValueError("Invalid paired pyramid shapes")
        shuffled = 0.0
        mdshuffled = 0.0
        if mode == "shuffled_tir" and b > rois_per_image:
            ts = [x.roll(rois_per_image, 0) for x in ts]
            tir_mask = tir_mask.roll(rois_per_image, 0)
            tmeta = tmeta.roll(rois_per_image, 0)
            shuffled = 1.0
        actual = (rmeta / tmeta).log2().clamp(-3, 3)
        lr = actual
        if mode == "aopf_shuffled_metadata" and b > rois_per_image:
            lr = lr.roll(rois_per_image, 0)
            mdshuffled = 1.0
        rms = [
            F.interpolate(rgb_mask.float(), size=r.shape[-2:], mode="area").clamp(0, 1)
            for r in rs
        ]
        tms = [
            F.interpolate(tir_mask.float(), size=t.shape[-2:], mode="area").clamp(0, 1)
            for t in ts
        ]
        stats = {
            "aopf_sampling_ratio": (rmeta / tmeta).prod(1).sqrt(),
            "aopf_logrho_x": lr[:, 0],
            "aopf_logrho_y": lr[:, 1],
            "aopf_metadata_changed": (actual - lr).abs().amax(1).gt(1e-6).float(),
            "aopf_metadata_shuffled": lr.new_full((b,), mdshuffled),
            "aopf_shuffled_fraction": lr.new_full((b,), shuffled),
        }
        aligned = list(tf)
        caches = {}
        direct = [t.float() * tm * rm for t, tm, rm in zip(ts, tms, rms)]
        if mode in ("rgb_only", "resize_add"):
            zs = [torch.zeros_like(x) for x in direct] if mode == "rgb_only" else direct
            parts = None
        else:
            chunks = []

            def run(*x):
                return self._chunk(x[:3], x[3:6], x[6:9], x[9:12], x[12], mode)

            for i in range(0, b, self.cfg["roi_chunk"]):
                sl = slice(i, i + self.cfg["roi_chunk"])
                args = tuple(x[sl] for x in rs + ts + rms + tms) + (lr[sl],)
                chunks.append(
                    checkpoint(run, *args, use_reentrant=False)
                    if self.training
                    and self.cfg["checkpoint_attention"]
                    and torch.is_grad_enabled()
                    else run(*args)
                )
            parts = [torch.cat(x, 0) for x in zip(*chunks)]
            zs = parts[:3]
        for ix, (l, j, r, rm, z, base) in enumerate(
            zip(LEVELS, indices, rs, rms, zs, direct)
        ):
            aligned[j] = z.to(r.dtype)
            pre = "aopf_" + l + "_"
            mag = lambda x: x.detach().float().abs().mean((1, 2, 3))
            stats[pre + "update_ratio"] = mag(z) / mag(r).clamp_min(1e-6)
            stats[pre + "delta_resize_ratio"] = mag(z - base) / mag(base).clamp_min(
                1e-6
            )
            if parts is not None:
                a, u, p, m, route = parts[3 + ix * 5 : 8 + ix * 5]
                valid = (m.any(2)) & (rm > 0.5)
                validg = valid.expand(-1, self.g, -1, -1)

                def avg(x):
                    return (x * validg).sum((1, 2, 3)) / validg.sum(
                        (1, 2, 3)
                    ).clamp_min(1)

                af = a.float()
                u.float()
                pf = p.float()
                stats[pre + "peak"] = avg(af.max(2).values)
                stats[pre + "tv_prior"] = avg(0.5 * (af - pf).abs().sum(2))
                stats[pre + "entropy"] = avg(-(af * af.clamp_min(1e-8).log()).sum(2))
                stats[pre + "query_valid"] = validg.float().mean((1, 2, 3))
                route_heads = route
                route = route_heads.mean(1)
                # TV distance of each head from the head-mean source distribution.
                # Zero implies identical head routing, not necessarily poor detection.
                stats[pre + "head_route_tv"] = avg(
                    0.5 * (route_heads - route[:, None]).abs().sum(2)
                )
                stats[pre + "head_route_entropy"] = avg(
                    -(route_heads * route_heads.clamp_min(1e-8).log()).sum(2)
                )
                for hi in range(self.g):
                    for si, k in enumerate(LEVELS):
                        stats[pre + f"head{hi + 1}_route_" + k] = (
                            route_heads[:, hi, si] * valid[:, 0]
                        ).sum((1, 2)) / valid[:, 0].sum((1, 2)).clamp_min(1)
                for si, k in enumerate(LEVELS):
                    stats[pre + "route_" + k] = (route[:, si] * valid[:, 0]).sum(
                        (1, 2)
                    ) / valid[:, 0].sum((1, 2)).clamp_min(1)
                if mode != "shuffled_tir":
                    caches[l] = dict(
                        a=a,
                        u=u,
                        p=p,
                        m=m,
                        rm=rm.detach(),
                        valid=validg,
                        route=route,
                        search=[self._search(l, k)[0] for k in LEVELS],
                        source_masks=tms,
                    )
                    caches[l]["route_heads"] = route_heads
        return aligned, stats, {"aopf_levels": caches} if caches else None


@torch.no_grad()
def aopf_diagnostics(cache, boxes):
    if cache is None:
        return {}
    rr, tt, ok = boxes
    out = {}
    for l, c in cache["aopf_levels"].items():
        a, u, p, m, rm, valid = [c[k] for k in ("a", "u", "p", "m", "rm", "valid")]
        hw = rm.shape[-2:]
        target = (
            torch.cat(
                [
                    sample_candidates(
                        occupancy(tt.float(), tm.shape[-2:]) * (tm > 1e-6), hw, rad
                    )
                    for tm, rad in zip(c["source_masks"], c["search"])
                ],
                2,
            )
            * m
        )
        reach = target.max(2).values
        weight = occupancy(rr.float(), hw) * rm * valid * ok.reshape(-1, 1, 1, 1)
        eligible = weight * (reach > 1e-8)

        def mass(x, v):
            return float(((x.float() * target).sum(2) * v).sum())

        vals = dict(
            target_mass_num=mass(a, weight),
            uniform_mass_num=mass(u, weight),
            prior_mass_num=mass(p, weight),
            reach_mass_num=float((reach * weight).sum()),
            fg_weight=float(weight.sum()),
            reachable_weight=float(eligible.sum()),
            reachable_mass_num=mass(a, eligible),
            reachable_uniform_num=mass(u, eligible),
            reachable_prior_num=mass(p, eligible),
        )
        out.update({"aopf_" + l + "_" + k: v for k, v in vals.items()})
    return out


def report_levels(out, counts):
    for l in LEVELS:
        pre = "aopf_" + l + "_"
        if pre + "fg_weight" not in counts:
            continue
        d = counts[pre + "fg_weight"]
        e = counts.get(pre + "reachable_weight", 0)
        for key, num, den in [
            ("target_mass", "target_mass_num", d),
            ("uniform_mass", "uniform_mass_num", d),
            ("prior_mass", "prior_mass_num", d),
            ("reach_mass", "reach_mass_num", d),
            ("reachable_fraction", "reachable_weight", d),
            ("reachable_mass", "reachable_mass_num", e),
            ("reachable_prior", "reachable_prior_num", e),
            ("reachable_uniform", "reachable_uniform_num", e),
        ]:
            out[pre + key] = counts.get(pre + num, 0) / den if den > 0 else None
        for k in ("uniform", "prior"):
            out[pre + "gain_" + k] = (
                out[pre + "target_mass"] - out[pre + k + "_mass"] if d > 0 else None
            )
