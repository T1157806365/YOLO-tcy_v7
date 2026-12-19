from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import nms

from engine.evaluator import postprocess_predictions
from models.rgbt_model import RGBTDetectionModel

from .acri import ACRI
from .aopf import AOPF, aopf_diagnostics, sampling_metadata
from .geometry import (
    box_edges,
    grid,
    high_to_sem,
    iou,
    local_labels,
    local_pair_boxes,
    meta,
    pair_gt,
    source_mask,
    visible,
)
from .regions import PriorSettings, SemanticField, build_prior, paired_assist


@torch.no_grad()
def discover_pyramid(d):
    # Probe actual backbone outputs; do not update BN or consume random numbers.
    states = [(module, module.training) for module in d.modules()]
    param = next(d.parameters())
    size = 256
    x = torch.zeros(1, 3, size, size, device=param.device, dtype=param.dtype)
    try:
        d.eval()
        r = d.forward_rgb_backbone(x)
        t = d.forward_tir_backbone(x)
    finally:
        for module, training in states:
            module.training = training

    def stride(i):
        a, b = r[i], t[i]
        if not (
            torch.is_tensor(a)
            and torch.is_tensor(b)
            and a.ndim == 4
            and a.shape == b.shape
        ):
            raise ValueError(
                f"Detector requires matching RGB/TIR backbone features at layer {i}"
            )
        h, w = a.shape[-2:]
        if size % h or size % w or h != w:
            raise ValueError(f"Unexpected feature shape at layer {i}: {a.shape}")
        return size // h

    ids = list(d.fusion_indices)
    strides = [stride(i) for i in ids]
    if strides != [8, 16, 32]:
        raise ValueError(
            f"Detector requires P3/P4/P5 (8/16/32); got {list(zip(ids, strides))}"
        )
    return [int(r[i].shape[1]) for i in ids]


class Detector(nn.Module):
    architecture = "v7_acri_aopf27"

    def __init__(self, cfg, pretrained=True, verbose=True):
        super().__init__()
        self.cfg = cfg
        m = cfg["model"]
        self.epoch = 0
        self.nc = 1
        self.names = {0: "UAV"}
        self.detector = d = RGBTDetectionModel(m["name"], pretrained, verbose)
        self.end2end = d.end2end
        channels = discover_pyramid(d)
        self.p3 = d.fusion_indices[0]
        self.use_acri = m["use_acri"]
        self.use_aopf = m["use_aopf"]
        self.num_rois = 2 if self.use_acri else 1
        self.size = m["local_input"]
        self.min_visible = m["min_visible"]
        if self.use_acri:
            self.global_rgb = deepcopy(nn.ModuleList(list(d.model)[: self.p3 + 1]))
            self.global_tir = deepcopy(
                nn.ModuleList(list(d.tir_backbone)[: self.p3 + 1])
            )
            self.acri = ACRI(channels[0], m["acri"])
        with torch.random.fork_rng(devices=[]):
            self.aopf = AOPF(channels, m["aopf"]) if self.use_aopf else None
        for key in ("box", "cls", "dfl"):
            setattr(d.args, key, float(cfg["loss"][key]))
        d.args.epochs = int(cfg["train"]["epochs"])
        if verbose:
            print(
                f"YOLO26s | ACRI={self.use_acri} | AOPF={self.use_aopf} | P3/P4/P5 | views={self.num_rois}"
            )

    def set_epoch(self, e):
        self.epoch = e

    def encode(self, batch, training):
        b = len(batch["rgb_img"])
        k = self.num_rois
        n = b * k
        d = self.detector
        m = self.cfg["model"]
        s = self.size
        ro = to = None
        if self.use_acri:
            _, r = d._run_layers(self.global_rgb, batch["rgb_semantic_img"])
            _, t = d._run_layers(self.global_tir, batch["tir_img"])
            r, t = r[self.p3], t[self.p3]
            rm = source_mask(batch, "rgb", r)
            tm = source_mask(batch, "tir", t)
            with torch.autocast(device_type=r.device.type, enabled=False):
                ro, to = self.acri(r, t, rm, tm)
                regions, query = self.acri.select_regions(
                    ro, to, batch, self.epoch, training
                )
                field = SemanticField.from_mapping(to)
                prior = build_prior(
                    regions["extent"],
                    query,
                    field,
                    PriorSettings.from_config(m["acri"]),
                )
                p = {**regions, **prior}
                p["tir_assisted"] = torch.zeros_like(p["assisted"])
                if (
                    training
                    and m["acri"].get("use_gt_assist", True)
                    and m["acri"].get("paired_gt_assist", True)
                ):
                    p, p["tir_assisted"] = paired_assist(p, query, field, batch)
            acq = self.acri.acquire_pair(p, batch, s)
            so = acq["origin"].reshape(n, 2)
            sz = acq["extent"].reshape(n, 2)
            rgb = acq["rgb"]
            tir = acq["tir"]
            square_valid = acq["mask"]
        else:
            rgb = batch["rgb_semantic_img"]
            tir = batch["tir_img"]
            o = rgb.new_zeros(b, 1, 2, dtype=torch.float32)
            z = torch.ones_like(o)
            so, sz = o[:, 0], z[:, 0]
            p = dict(origin=o, extent=z, aux={})
            square_valid = source_mask(batch, "tir", tir)[:, None].float()
        rf = d.forward_rgb_backbone(rgb)
        tf = d.forward_tir_backbone(tir)
        fused = list(rf)
        stats, cache = {}, None
        if self.use_acri or self.use_aopf:
            # RGB high-letterbox valid mask on local P3 grid, not semantic pad approximation.
            with torch.no_grad():
                if self.use_acri:
                    hr, wr = batch["rgb_img"].shape[-2:]
                    dims = rgb.new_tensor([wr, hr], dtype=torch.float32)
                    ratio, pad = meta(batch["rgb_ratio_pad"], rgb.float())
                    shape = (
                        rgb.new_tensor(
                            [[w, h] for h, w in batch["rgb_ori_shape"]],
                            dtype=torch.float32,
                        )
                        * ratio
                    )
                    q = (
                        p["origin"].reshape(n, 1, 1, 2)
                        + grid(*rf[self.p3].shape[-2:], rgb)[None]
                        * p["extent"].reshape(n, 1, 1, 2)
                    ) * dims
                    lo = pad.repeat_interleave(k, 0)[:, None, None]
                    hi = (pad + shape).repeat_interleave(k, 0)[:, None, None]
                    rm = ((q >= lo) & (q < hi)).all(-1)[:, None].float()
                else:
                    rm = source_mask(batch, "rgb", rf[self.p3])[:, None].float()
        if self.use_aopf:
            aligned, stats, cache = self.aopf(
                rf,
                tf,
                d.fusion_indices,
                square_valid,
                rm,
                rois_per_image=k,
                metadata=sampling_metadata(batch, p, sz, s),
            )
        elif self.use_acri:
            aligned = list(tf)
            for j in d.fusion_indices:
                tm = F.interpolate(
                    square_valid.float(), size=tf[j].shape[-2:], mode="area"
                )
                thermal = tf[j].float() * tm
                if j == self.p3:
                    thermal = thermal * rm
                aligned[j] = thermal.to(rf[j].dtype)
        else:
            aligned = tf
        for j in d.fusion_indices:
            fused[j] = rf[j] + aligned[j]
        raw = d.forward_head(fused)
        return raw, dict(
            p=p,
            ro=ro,
            to=to,
            rgb=rgb,
            tir=tir,
            valid=square_valid,
            tir_origin=so,
            tir_extent=sz,
            aopf_stats=stats,
            aopf_cache=cache,
        )

    @torch.no_grad()
    def attention_metrics(self, batch, x):
        if x["aopf_cache"] is None:
            return {}
        if not self.use_acri:
            batch = {**batch, "rgb_bboxes": batch["rgb_semantic_bboxes"]}
        boxes = local_pair_boxes(
            batch, x["p"], x["tir_origin"], x["tir_extent"], self.min_visible
        )
        return aopf_diagnostics(x["aopf_cache"], boxes)

    def forward(self, batch):
        raw, x = self.encode(batch, True)
        p = x["p"]
        l = self.cfg["loss"]
        b = len(batch["rgb_img"])
        k = self.num_rois
        zero = x["rgb"].new_zeros((), dtype=torch.float32)
        proposal = assoc = zero
        with torch.autocast(device_type=x["rgb"].device.type, enabled=False):
            if self.use_acri:
                r = self.acri.supervise(
                    x["ro"], batch["rgb_semantic_bboxes"], batch["rgb_batch_idx"]
                )
                t = self.acri.supervise(
                    x["to"], batch["tir_bboxes"], batch["tir_batch_idx"]
                )
                assoc = self.acri.association_loss(x["ro"], x["to"], batch)
                proposal = (
                    r
                    + t
                    + l["association"] * assoc
                    + sum(l[name] * v for name, v in p["aux"].items())
                )
        if self.use_acri:
            labels = local_labels(batch, p["origin"], p["extent"], self.min_visible)
        else:
            labels = dict(
                rgb_bboxes=batch["rgb_semantic_bboxes"],
                rgb_cls=batch["rgb_cls"],
                rgb_batch_idx=batch["rgb_batch_idx"],
            )
        labels.update(rgb_img=x["rgb"], tir_img=x["tir"])
        det, _ = self.detector.loss(labels, preds=raw)
        det = det.sum() / max(b * k, 1)
        total = l["det"] * det + l["proposal"] * proposal
        stats = dict(
            total=total.detach(),
            det=det.detach(),
            proposal=proposal.detach(),
            association=assoc.detach(),
            roi_px=(p["extent"][..., 0] * batch["rgb_img"].shape[-1]).mean().detach(),
            tir_roi_w=(x["tir_extent"][:, 0] * batch["tir_img"].shape[-1])
            .mean()
            .detach(),
            tir_valid=x["valid"].mean().detach(),
        )
        if self.use_acri:
            stats.update(
                gt_assisted=p["assisted"].float().mean(),
                tir_gt_assisted=p["tir_assisted"].float().mean(),
            )
            stats.update(
                {
                    (
                        "candidate_" + name
                        if not name.startswith("candidate_")
                        else name
                    ): v.detach()
                    for name, v in p["aux"].items()
                }
            )
        stats.update({key: v.detach().mean() for key, v in x["aopf_stats"].items()})
        stats.update(
            {
                key: zero.new_tensor(v)
                for key, v in self.attention_metrics(batch, x).items()
            }
        )
        return total, stats

    @torch.no_grad()
    def predict(self, batch):
        raw, x = self.encode(batch, False)
        p = x["p"]
        k = self.num_rois
        ev = self.cfg["eval"]
        s = self.size
        det = postprocess_predictions(raw, ev["conf"], ev["max_det"])
        hs, ws = batch["rgb_semantic_img"].shape[-2:]
        x["local_detections"] = det
        if not self.use_acri:
            return det, x
        out = []
        for i in range(len(batch["rgb_img"])):
            boxes = []
            scores = []
            classes = []
            for j in range(k):
                r = det[i * k + j]
                bb = r["bboxes"].float().reshape(-1, 2, 2) / s
                bb = bb * p["extent"][i, j] + p["origin"][i, j]
                bb = high_to_sem(batch, bb, i).clamp(0, 1) * bb.new_tensor([ws, hs])
                bb = bb.reshape(-1, 4)
                ok = (bb[:, 2:] > bb[:, :2]).all(1)
                boxes.append(bb[ok])
                scores.append(r["conf"][ok].float())
                classes.append(r["cls"][ok].float())
            boxes = torch.cat(boxes)
            scores = torch.cat(scores)
            classes = torch.cat(classes)
            keep = nms(boxes, scores, ev["crop_nms_iou"])[: ev["max_det"]]
            out.append(dict(bboxes=boxes[keep], conf=scores[keep], cls=classes[keep]))
        return out, x

    @torch.no_grad()
    def diagnostics(self, batch, x):
        p = x["p"]
        o, z = p["origin"], p["extent"]
        b, k = o.shape[:2]
        so = x["tir_origin"].reshape(b, k, 2)
        sz = x["tir_extent"].reshape(b, k, 2)
        r, t, ok = pair_gt(batch)
        rr = torch.cat((o, o + z), -1)
        tr = torch.cat((so, so + sz), -1)
        cov = visible(box_edges(r)[:, None], rr) >= self.min_visible
        tcov = visible(box_edges(t)[:, None], tr.clamp(0, 1)) >= self.min_visible
        eligible = ok[:, None] & cov & tcov
        out = dict(
            pair_total=int(ok.sum()),
            eligible=int(eligible.sum()),
            roi_count=b * k,
            acquired_rois=b * k if self.use_acri else 0,
            rgb_total=0,
            rgb_top1=0,
            rgb_topk=0,
            tir_square_covered=int((tcov & ok[:, None]).any(1).sum()),
            joint_covered=int(eligible.any(1).sum()),
            tir_valid_sum=float(x["valid"].mean((1, 2, 3)).sum()),
            roi_px_sum=float((z[..., 0] * batch["rgb_img"].shape[-1]).sum()),
            tir_w_sum=float((sz[..., 0] * batch["tir_img"].shape[-1]).sum()),
            tir_h_sum=float((sz[..., 1] * batch["tir_img"].shape[-2]).sum()),
        )
        for i in range(b):
            rb = batch["rgb_bboxes"][batch["rgb_batch_idx"] == i]
            v = visible(box_edges(rb)[:, None], rr[i, None])
            out["rgb_total"] += len(rb)
            out["rgb_top1"] += int((v[:, 0] >= self.min_visible).sum())
            out["rgb_topk"] += int((v.amax(1) >= self.min_visible).sum())
        out["roi2_exclusive"] = out["rgb_topk"] - out["rgb_top1"]
        rl = (r[:, None, :2] - o) / z
        rw = r[:, None, 2:] / z
        ref = box_edges(torch.cat((rl, rw), -1))
        native = iou(
            ref,
            box_edges(torch.cat(((t[:, None, :2] - so) / sz, t[:, None, 2:] / sz), -1)),
        )
        out["native_iou_sum"] = float((native * eligible).sum())
        out["native_top1_sum"] = float((native[:, 0] * eligible[:, 0]).sum())
        if self.use_acri:
            prior = p["tir_center"]
            pe = p["tir_search_extent"]
            prior_hit = (
                visible(
                    box_edges(t)[:, None],
                    torch.cat((prior - pe / 2, prior + pe / 2), -1).clamp(0, 1),
                )
                >= self.min_visible
            )
            hc = p["hyp_center"]
            he = p["hyp_extent"]
            hit = (
                visible(
                    box_edges(t)[:, None, None],
                    torch.cat((hc - he / 2, hc + he / 2), -1).clamp(0, 1),
                )
                >= self.min_visible
            )
            side = z[..., 0] * batch["rgb_img"].shape[-1]
            lo = self.cfg["model"]["acri"]["min_crop"]
            hi = self.cfg["model"]["acri"]["max_crop"]
            out.update(
                prior_covered=int((prior_hit & ok[:, None]).any(1).sum()),
                hyp_hit=int((hit & ok[:, None, None]).any((1, 2)).sum()),
                roi_min_count=int((side <= lo + 0.01).sum()),
                roi_max_count=int((side >= hi - 0.01).sum()),
                roi_near_min=int((side <= lo + 16).sum()),
                roi_near_max=int((side >= hi - 16).sum()),
                roi_lt480=int((side < 480).sum()),
                roi_480_640=int(((side >= 480) & (side < 640)).sum()),
                roi_ge640=int((side >= 640).sum()),
            )
            rd = (
                (o[:, 0] + z[:, 0] / 2 - o[:, 1] - z[:, 1] / 2)
                * o.new_tensor([batch["rgb_img"].shape[-1], batch["rgb_img"].shape[-2]])
            ).norm(dim=-1)
            td = (
                (so[:, 0] + sz[:, 0] / 2 - so[:, 1] - sz[:, 1] / 2)
                * o.new_tensor([batch["tir_img"].shape[-1], batch["tir_img"].shape[-2]])
            ).norm(dim=-1)
            out.update(
                roi_pair_count=b,
                rgb_center_distance_sum=float(rd.sum()),
                tir_center_distance_sum=float(td.sum()),
                rgb_same_center_count=int((rd <= 1).sum()),
                tir_same_center_count=int((td <= 1).sum()),
                rgb_pair_iou_sum=float(iou(rr[:, 0], rr[:, 1]).sum()),
                tir_pair_iou_sum=float(iou(tr[:, 0], tr[:, 1]).sum()),
                rgb_duplicate_index_count=int(
                    (p["selected_index"][:, 0] == p["selected_index"][:, 1]).sum()
                ),
                tir_association_similarity_sum=float(
                    F.cosine_similarity(
                        p["tir_prob"][:, 0].float(), p["tir_prob"][:, 1].float(), dim=-1
                    ).sum()
                ),
            )
        for key, value in x["aopf_stats"].items():
            out[key + "_sum"] = float(value.sum())
        out.update(self.attention_metrics(batch, x))
        return out
