"""SON Lean for the original validation pipeline, after strict load."""

from functools import lru_cache
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from models.aopf import LEVELS, distribution, masked_route


def _group(x):
    # B,G,D,H,W -> B,G,L,4,D. Row-major tiles, then row-major queries.
    b, g, d, h, w = x.shape
    return (
        x.reshape(b, g, d, h // 2, 2, w // 2, 2)
        .permute(0, 1, 3, 5, 4, 6, 2)
        .reshape(b, g, -1, 4, d)
    )


def _image(x, h, w):
    b, g, _, _, d = x.shape
    return (
        x.reshape(b, g, h // 2, w // 2, 2, 2, d)
        .permute(0, 1, 6, 2, 4, 3, 5)
        .reshape(b, g, d, h, w)
    )


@lru_cache(maxsize=48)
@torch.inference_mode(False)
@torch.no_grad()
def _layout(h, w, hs, ws, rad, sigma, device):
    """Cache only small, data-independent tensors, never inputs or weights."""
    if h % 2 or w % 2:
        raise ValueError("SON requires even query maps (80/40/20 at local640)")
    delta = range(-rad, rad + 1)
    offsets = [(dy, dx) for dy in delta for dx in delta]
    n = len(offsets)
    off = torch.tensor(offsets, device=device, dtype=torch.float32)
    prior = (-off.square().sum(-1) / (2 * sigma * sigma)).view(1, 1, n, 1, 1)
    queries = [(0, 0), (0, 1), (1, 0), (1, 1)]
    if (hs, ws) == (h, w):
        side = 2 * rad + 2
        ids = [
            [(i + dy + rad) * side + j + dx + rad for dy, dx in offsets]
            for i, j in queries
        ]
        grid = None
    else:
        # Exact rational keys in source cells multiplied by (h,w). Neighbouring
        # fractional phases are never rounded together. Use the first matching
        # coordinate for duplicates, with align_corners=False like AOPF27.
        mapping, picks, ids = {}, [], []
        for i, j in queries:
            row = []
            for dy, dx in offsets:
                point = (i * hs + dy * h, j * ws + dx * w)
                if point not in mapping:
                    mapping[point] = len(picks)
                    picks.append((i, j, dy, dx))
                row.append(mapping[point])
            ids.append(row)
        y = torch.arange(0, h, 2, device=device, dtype=torch.float32)
        x = torch.arange(0, w, 2, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        i, j, dy, dx = torch.tensor(picks, device=device, dtype=torch.float32).T
        gy = (yy.reshape(-1, 1) + i + 0.5) * 2 / h - 1 + (2 * dy / hs)
        gx = (xx.reshape(-1, 1) + j + 0.5) * 2 / w - 1 + (2 * dx / ws)
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
        if len(picks) == 4 * n:
            # Disjoint phases. Query-major positions need no gather or scatter.
            return grid, None, prior
    return (
        grid,
        torch.tensor(ids, device=device, dtype=torch.long).view(1, 1, 1, 4, n),
        prior,
    )


def _windows(packed, h, w, rad, grid):
    b, c = packed.shape[:2]
    if grid is not None:
        return F.grid_sample(
            packed,
            grid.expand(b, -1, -1, -1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
    side = 2 * rad + 2
    # One padded 6x6 or 4x4 source window for each tile; no im2col per query.
    x = F.pad(packed, (rad,) * 4)
    return (
        x.unfold(2, side, 2).unfold(3, side, 2).reshape(b, c, h * w // 4, side * side)
    )


def son_bank(bank):
    # Already masked by AOPF._chunk. Keep mask real-valued during sampling.
    return tuple(torch.cat(t, dim=1) for t in bank)


def local_infer(module, q, bank, level):
    b, g, d, h, w = q.shape
    dv = module.v // g
    L = h * w // 4
    qg = _group(q)
    local, evidence, available = [], [], []
    for source, packed in zip(("p3", "p4", "p5"), bank):
        rad, sigma = module._search(level, source)
        n = (2 * rad + 1) ** 2
        grid, idx, prior = _layout(h, w, *packed.shape[-2:], rad, sigma, q.device)
        obs = _windows(packed, h, w, rad, grid)
        u = obs.size(-1)
        key, val, m = obs.split([g * d, g * dv, 1], dim=1)
        key = F.normalize(key.reshape(b, g, d, L, u), dim=2, eps=1e-4).permute(
            0, 1, 3, 2, 4
        )
        val = val.reshape(b, g, dv, L, u).permute(0, 1, 3, 4, 2)
        if idx is None:
            key = key.reshape(b, g, L, d, 4, n).transpose(3, 4)
            score = (qg.unsqueeze(-2) @ key).squeeze(-2)
            m = m.reshape(b, 1, L, 4, n)
        else:
            # Only scalar logits and mask weights are indexed, never K/V vectors.
            ix = idx.expand(b, g, L, 4, n)
            score = (qg @ key).gather(-1, ix)
            m = m.unsqueeze(3).expand(-1, -1, -1, 4, -1).gather(-1, ix[:, :1])
        score = score.movedim(-1, 2) / module.cfg["temperature"]
        m = m.movedim(-1, 2).clamp(0, 1)
        p = distribution(prior.expand_as(score), m)
        a = distribution(score + prior, m)
        ev = torch.logsumexp(score + p.clamp_min(1e-30).log(), dim=2)
        evidence.append(_image(ev.unsqueeze(-1), h, w).squeeze(2))
        ok = _image((m > 1e-6).any(2).unsqueeze(-1), h, w)[:, 0, 0]
        available.append(ok)
        aw = a.movedim(2, -1)
        if idx is None:
            z = (aw.unsqueeze(-2) @ val.reshape(b, g, L, 4, n, dv)).squeeze(-2)
        else:
            # Each individual row has unique indices. All unselected positions
            # get zero weight, including neighbours belonging to another query.
            z = aw.new_zeros(b, g, L, 4, u).scatter(-1, ix, aw) @ val
        local.append(_image(z, h, w).reshape(b, module.v, h, w))
    return local, evidence, available


def compute(m, rs, ts, rms, tms, lr):
    b, g, d, v = len(rs[0]), m.g, m.d, m.v
    bank = []
    for level, x, tm in zip(LEVELS, ts, tms):
        masked = x.float() * tm
        bank.append((m.key[level](masked), m.value[level](masked), tm))
    bank = son_bank(bank)
    out = []
    for level, x, rm in zip(LEVELS, rs, rms):
        h, w = x.shape[-2:]
        q = F.normalize(
            m.query[level](x.float() * rm).reshape(b, g, d, h, w), dim=2, eps=1e-4
        )
        local, ev, ok = local_infer(m, q, bank, level)
        valid = torch.stack(ok, 1) & (rm > 1e-6)
        logits = q.new_zeros(b, g, 3, h, w)
        if m.cfg["use_content"]:
            logits = logits + m.route_content[level](q.reshape(b, g * d, h, w)).reshape(
                b, g, 3, h, w
            )
        if m.cfg["use_native_sampling"]:
            logits = logits + m.route_metadata[level](lr.float()).reshape(b, g, 3, 1, 1)
        if m.cfg["use_match_evidence"]:
            logits = logits + torch.stack(ev, 2)
        route = masked_route(
            logits / m.cfg["routing_temperature"], valid[:, None], dim=2
        )
        mixed = sum(
            route[:, :, i, None] * z.reshape(b, g, v // g, h, w)
            for i, z in enumerate(local)
        )
        out.append(m.output[level](mixed.reshape(b, v, h, w)) * rm)
    return out


def lean(
    m,
    rf,
    tf,
    indices,
    tir_mask,
    rgb_mask=None,
    rois_per_image=2,
    metadata=None,
):
    if m.training or m.diagnostic_mode != "full":
        raise RuntimeError("Only for full eval with diagnostics disabled")
    m._bench_calls += 1
    rs = [rf[i] for i in indices]
    ts = [tf[i] for i in indices]
    b = len(rs[0])
    with torch.autocast(device_type=rs[0].device.type, enabled=False):
        r, t = metadata["rgb"], metadata["tir"]
        both = torch.cat((r, t), 1)
        if (
            r.shape != (b, 2)
            or t.shape != (b, 2)
            or not bool((torch.isfinite(both) & (both > 0)).all())
        ):
            raise ValueError("Bad ROI metadata")
        lr = (r / t).log2().clamp(-3, 3)
        rms = [
            F.interpolate(rgb_mask.float(), size=x.shape[-2:], mode="area").clamp(0, 1)
            for x in rs
        ]
        tms = [
            F.interpolate(tir_mask.float(), size=x.shape[-2:], mode="area").clamp(0, 1)
            for x in ts
        ]
        chunks = []
        for i in range(0, b, m._bench_chunk):
            sl = slice(i, i + m._bench_chunk)
            chunks.append(
                compute(m, *[[x[sl] for x in xs] for xs in (rs, ts, rms, tms)], lr[sl])
            )
        aligned = list(tf)
        for j, parts in zip(indices, zip(*chunks)):
            aligned[j] = (parts[0] if len(parts) == 1 else torch.cat(parts, 0)).to(
                rf[j].dtype
            )
        return aligned, {}, None


def validate_lean(net, args):
    if (
        not net.use_acri
        or not net.use_aopf
        or net.training
        or args.diagnostic != "full"
    ):
        raise ValueError("SON Lean requires 27 Full in eval mode")
    m = net.aopf
    if (m.g, m.d, m.v) != (4, 16, 128):
        raise ValueError("Expected 4x16, V128")


def evaluate_lean(evaluate, net, loader, device, cfg, args, epoch, **kwargs):
    # Bind only the loaded instance. deepcopy used for FLOPs retains this forward.
    m = net.aopf
    saved = {
        k: vars(m)[k]
        for k in ("forward", "_bench_chunk", "_bench_calls")
        if k in vars(m)
    }
    print(
        "[SON LEAN] P345; ROI chunk=%d; AMP=%s; attention diagnostics off"
        % (args.son_chunk, device.type == "cuda" and cfg["train"]["amp"]),
        flush=True,
    )
    try:
        m._bench_chunk = args.son_chunk
        m._bench_calls = 0
        m.forward = MethodType(lean, m)
        report = evaluate(net, loader, device, cfg, **kwargs)
        if not m._bench_calls:
            raise RuntimeError("SON Lean was never called, no report will be written")
    finally:
        for key in ("forward", "_bench_chunk", "_bench_calls"):
            if key in saved:
                setattr(m, key, saved[key])
            elif key in vars(m):
                delattr(m, key)
    report["inference_backend"] = "son_lean"
    report["son_chunk"] = args.son_chunk
    report["roi_chunk_configured"] = m.cfg["roi_chunk"]
    report["aopf_attention_diagnostics"] = False
    report["amp"] = bool(cfg["train"]["amp"])
    report["warmup"] = args.warmup
    report["device"] = str(device)
    report["cfg_file"] = str(Path(args.cfg).resolve())
    report["checkpoint_epoch"] = int(epoch) + 1
    report["routing_temperature"] = m.cfg["routing_temperature"]
    return report
