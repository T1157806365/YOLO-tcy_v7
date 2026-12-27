from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.metrics import DetMetrics

from datasets.rsdt_dataset import build_rsdt_dataset
from engine.evaluator import (
    prepare_semantic_ground_truth,
    process_single_image,
    tensor_to_bgr,
)
from engine.runtime import (
    autocast_context,
    parse_device_ids,
    preprocess_batch,
    select_device,
    set_seed,
    synchronize,
)
from models.aopf import MODES, report_levels
from models.model import Detector

from .config import DEFAULT_CFG, load_cfg
from .weights import load_model_weights


def make_loader(cfg, split, batch, workers, rank=0, world=1):
    d = cfg["data"]
    a = cfg["augment"]
    train = split == "train"
    ds = build_rsdt_dataset(
        rgb_yaml=d["rgb"],
        tir_yaml=d["tir"],
        split=split,
        rgb_high_imgsz=d["rgb_imgsz"],
        rgb_semantic_imgsz=d["rgb_semantic_imgsz"],
        tir_imgsz=d["tir_imgsz"],
        pair_mode=d["pair_mode"],
        augment=train,
        fliplr=a.get("fliplr", 0.5),
        flipud=a.get("flipud", 0.0),
        photo_cfg=a if train else None,
        strict_pair=True,
    )
    # EQ1920_ABLATION: match train/val/test resize behavior, including visualization.
    # RSDTPairedDataset reads samples lazily using self.scaleup.
    if (
        not cfg["model"]["use_acri"]
        and cfg["model"]["local_input"] == d["rgb_imgsz"] == d["rgb_semantic_imgsz"] == d["tir_imgsz"] == 1920
    ):
        ds.scaleup = True
        print("[EQ1920] Full-image paired letterbox 1920; scaleup=True", flush=True)
    collate = ds.collate_fn
    sampler = None
    if world > 1:
        if train:
            sampler = DistributedSampler(
                ds,
                num_replicas=world,
                rank=rank,
                shuffle=True,
                seed=cfg["train"]["seed"],
                drop_last=False,
            )
        else:
            ds = Subset(
                ds, range(rank, len(ds), world)
            )  # No duplicate validation samples.
    loader = DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        shuffle=train and sampler is None,
        sampler=sampler,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=False,
    )
    return loader, sampler


def summarize(c):

    def div(a, b):
        return c[a] / c[b] if a in c and c.get(b, 0) > 0 else None

    return dict(
        rgb_center_distance_px=div("rgb_center_distance_sum", "roi_pair_count"),
        tir_center_distance_px=div("tir_center_distance_sum", "roi_pair_count"),
        rgb_same_center_ratio=div("rgb_same_center_count", "roi_pair_count"),
        tir_same_center_ratio=div("tir_same_center_count", "roi_pair_count"),
        rgb_duplicate_index_ratio=div("rgb_duplicate_index_count", "roi_pair_count"),
        rgb_pair_iou=div("rgb_pair_iou_sum", "roi_pair_count"),
        tir_pair_iou=div("tir_pair_iou_sum", "roi_pair_count"),
        tir_association_similarity=div(
            "tir_association_similarity_sum", "roi_pair_count"
        ),
        tir_square_coverage=div("tir_square_covered", "pair_total"),
        rgb_top1_coverage=div("rgb_top1", "rgb_total"),
        rgb_topk_coverage=div("rgb_topk", "rgb_total"),
        tir_prior_coverage=div("prior_covered", "pair_total"),
        joint_coverage=div("joint_covered", "pair_total"),
        mean_rgb_roi_px=div("roi_px_sum", "roi_count"),
        mean_tir_roi_w=div("tir_w_sum", "roi_count"),
        mean_tir_roi_h=div("tir_h_sum", "roi_count"),
        tir_valid_ratio=div("tir_valid_sum", "roi_count"),
        roi_min_fraction=div("roi_min_count", "roi_count"),
        roi_max_fraction=div("roi_max_count", "roi_count"),
        eligible_rois=c.get("eligible", 0),
        valid_pairs=c.get("pair_total", 0),
        total_rgb_gt=c.get("rgb_total", 0),
        roi2_exclusive_coverage=div("roi2_exclusive", "rgb_total"),
        tir_hypothesis_coverage=div("hyp_hit", "pair_total"),
        roi_near_min_fraction=div("roi_near_min", "roi_count"),
        roi_near_max_fraction=div("roi_near_max", "roi_count"),
        roi_lt480_fraction=div("roi_lt480", "roi_count"),
        roi_480_640_fraction=div("roi_480_640", "roi_count"),
        roi_ge640_fraction=div("roi_ge640", "roi_count"),
    )


@torch.no_grad()
def profile_yolo_flops(net, batch):
    from copy import deepcopy

    import thop
    from ultralytics.nn.tasks import BaseModel

    class ProfileModel(BaseModel):
        def __init__(self, source):
            torch.nn.Module.__init__(self)
            self.model = torch.nn.ModuleList([deepcopy(source).float().eval()])

        def forward(self, inputs):
            return self.model[0].encode(inputs, False)[0]

        def info(self, *args, **kwargs):
            return None

        def is_fused(self, *args, **kwargs):
            return False

    inputs = {
        k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.items()
    }

    model = ProfileModel(net).eval()
    model.fuse(verbose=False)

    device = batch["rgb_img"].device

    with torch.autocast(device_type=device.type, enabled=False):
        macs, _ = thop.profile(model, inputs=(inputs,), verbose=False)
        from engine.full_flops import count_full_flops

        full = count_full_flops(model, inputs)

    n = len(batch["rgb_img"])
    gmacs = float(macs) / n / 1e9
    gflops = 2.0 * gmacs

    if not math.isfinite(gflops) or gflops <= 0:
        raise RuntimeError("Invalid THOP FLOPs")

    del model

    return {
        **full,
        "MACs_G": gmacs,
        "FLOPs_G": gflops,
        "FLOPs_method": "Ultralytics_THOP",
        "FLOPs_profile_pairs": n,
    }


def preview(batch, pred, x, idx, path):
    # Full-frame RGB/TIR with adaptive actual crops; first ROI pair also saved.
    p = x["p"]
    k = p["origin"].shape[1]
    r = tensor_to_bgr(batch["rgb_img"][idx])
    t = tensor_to_bgr(batch["tir_img"][idx])
    h, w = r.shape[:2]
    ht, wt = t.shape[:2]
    colors = [(255, 160, 20), (70, 210, 220), (180, 70, 230), (40, 180, 80)]
    for j in range(k):
        color = colors[j]
        o = p["origin"][idx, j]
        z = p["extent"][idx, j]

        def rect(im, lo, hi, wh):
            lo = (lo * lo.new_tensor(wh)).detach().cpu().int().tolist()
            hi = (hi * hi.new_tensor(wh)).detach().cpu().int().tolist()
            cv2.rectangle(im, tuple(lo), tuple(hi), color, 2)

        rect(r, o, o + z, (w, h))
        so = x["tir_origin"][idx * k + j]
        sz = x["tir_extent"][idx * k + j]
        rect(t, so, so + sz, (wt, ht))
        if "tir_prob" in p and p["tir_prob"].shape[-1] > 1:
            pc = p["tir_center"][idx, j]
            pe = p["tir_search_extent"][idx, j]
            rect(t, pc - pe / 2, pc + pe / 2, (wt, ht))
    sem = tensor_to_bgr(batch["rgb_semantic_img"][idx])
    gt = prepare_semantic_ground_truth(batch, idx)
    for bb in gt["bboxes"].detach().cpu().int().tolist():
        cv2.rectangle(sem, tuple(bb[:2]), tuple(bb[2:]), (0, 255, 0), 2)
    for bb, conf in zip(
        pred["bboxes"].detach().cpu().int().tolist(),
        pred["conf"].detach().cpu().tolist(),
    ):
        if conf >= 0.25:
            cv2.rectangle(sem, tuple(bb[:2]), tuple(bb[2:]), (0, 220, 255), 2)
    tiles = [
        cv2.resize(r, (640, 640)),
        cv2.resize(t, (640, 640)),
        sem,
        tensor_to_bgr(x["rgb"][idx * k]),
        tensor_to_bgr(x["tir"][idx * k]),
    ]
    tiles = [cv2.resize(z, (480, 480)) for z in tiles]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(tiles, axis=1))


@torch.no_grad()
def evaluate(
    net, loader, device, cfg, rank=0, world=1, plots=None, benchmark=False, warmup=3
):
    net.eval()
    ev = cfg["eval"]
    records = []
    counts = {}
    seen = 0
    seconds = 0.0
    flops_profile = None
    for bi, batch in enumerate(
        tqdm(loader, desc="Detector val/test", disable=rank != 0)
    ):
        batch = preprocess_batch(batch, device)
        n = len(batch["rgb_img"])
        if benchmark and bi == 0:
            if rank == 0:
                flops_profile = profile_yolo_flops(net, batch)
            for _ in range(warmup):
                with autocast_context(device, cfg["train"]["amp"]):
                    net.predict(batch)
        synchronize(device)
        start = time.perf_counter()
        with autocast_context(device, cfg["train"]["amp"]):
            preds, x = net.predict(batch)
        synchronize(device)
        seconds += time.perf_counter() - start
        c = net.diagnostics(batch, x)
        for key, v in c.items():
            counts[key] = counts.get(key, 0) + v
        iouv = torch.linspace(0.5, 0.95, 10, device=device)
        for i, p in enumerate(preds):
            gt = prepare_semantic_ground_truth(batch, i)
            tc = gt["cls"].float().cpu().numpy()
            records.append(
                dict(
                    tp=process_single_image(p, gt, iouv),
                    conf=p["conf"].float().cpu().numpy(),
                    pred_cls=p["cls"].float().cpu().numpy(),
                    target_cls=tc,
                    target_img=np.unique(tc),
                    im_name=str(batch["rgb_path"][i]),
                )
            )
            if plots is not None and seen + i < ev.get("preview_num", 8):
                preview(batch, p, x, i, Path(plots) / f"{seen + i:04d}.jpg")
        seen += n
    pack = (records, counts, seen, seconds)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(pack, gathered, dst=0)
        if rank != 0:
            return None
    else:
        gathered = [pack]
    records = []
    counts = {}
    seen = 0
    seconds = 0.0
    for rec, c, n, s in gathered:
        records += rec
        seen += n
        seconds += s
        for key, v in c.items():
            counts[key] = counts.get(key, 0) + v
    if not seen:
        raise RuntimeError("Empty evaluation split")
    metric = DetMetrics(names=net.names)
    for rec in records:
        metric.update_stats(rec)
    metric.process(plot=False)
    p, r, a50, ap = map(float, metric.mean_results())
    out = dict(
        P=p,
        R=r,
        AP50=a50,
        AP75=float(metric.box.map75),
        AP5095=ap,
        images=seen,
        **summarize(counts),
        counts=counts,
    )
    out.update(
        mean_roi_count=counts.get("acquired_rois", 0) / seen,
        detection_views_per_image=counts.get("roi_count", 0) / seen,
        native_iou_conditional=counts.get("native_iou_sum", 0) / counts["eligible"]
        if counts.get("eligible")
        else None,
        native_iou_top1_all=counts.get("native_top1_sum", 0) / counts["pair_total"]
        if counts.get("pair_total")
        else None,
    )
    for key, value in counts.items():
        if key.startswith("aopf_") and key.endswith("_sum"):
            out[key[:-4] + "_mean"] = value / max(counts["roi_count"], 1)
    report_levels(out, counts)
    if not net.use_acri:
        for key in list(summarize(counts)) + [
            "native_iou_conditional",
            "native_iou_top1_all",
        ]:
            out.pop(key, None)
    if benchmark:
        out.update(
            params_M=sum(p.numel() for p in net.parameters()) / 1e6,
            FPS=seen / max(seconds, 1e-8),
            seconds=seconds,
            **flops_profile,
        )
    return out


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _report_bad_grads(net, rank, e, bi, scale):
    from collections import Counter

    groups = Counter()
    examples = []
    for name, p in net.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        bad = ~torch.isfinite(g)
        n = int(bad.sum().item())
        if n:
            group = ".".join(name.split(".")[:2])
            groups[group] += 1
            if len(examples) < 16:
                examples.append(f"{name}:{n}/{g.numel()}")
    print(
        f"[NONFINITE GRAD] rank={rank} epoch={e + 1} batch={bi + 1} scale={scale:g} bad_parameter_tensors={sum(groups.values())} groups={dict(groups)} examples={examples}",
        flush=True,
    )
    if not groups:
        print(
            "[NONFINITE GRAD] Individual gradients finite but aggregate norm overflowed.",
            flush=True,
        )


def _pretty_epoch(e, cfg, sums, report, lr, train_seconds, gpu_mem, val_seconds, skips):
    print(
        f"[EPOCH {e + 1}/{cfg['train']['epochs']}] lr={lr:.7g} train={train_seconds:.1f}s val={val_seconds:.1f}s peak={gpu_mem:.2f}GiB skipped={skips}",
        flush=True,
    )

    def log(title, data, keys):
        print(
            "[" + title + "]",
            " ".join(f"{k}={data[k]:.5f}" for k in keys if data.get(k) is not None),
            flush=True,
        )

    log("TRAIN", sums, [k for k in sums if not k.startswith("aopf_")])
    if report:
        log(
            "VAL",
            report,
            [
                "P",
                "R",
                "AP50",
                "AP75",
                "AP5095",
                "rgb_top1_coverage",
                "rgb_topk_coverage",
                "joint_coverage",
                "mean_rgb_roi_px",
                "mean_tir_roi_w",
            ],
        )
    for title, data in [("TRAIN", sums), ("VAL", report)]:
        if data and cfg["model"]["use_aopf"]:
            log(
                title + " AOPF",
                data,
                [
                    k
                    for k in data
                    if k.startswith("aopf_")
                    and any(
                        w in k
                        for w in (
                            "gain_prior",
                            "update_ratio",
                            "grad_norm",
                            "sampling_ratio",
                            "query_valid",
                        )
                    )
                ],
            )


def train_main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default=DEFAULT_CFG)
    p.add_argument("--device")
    p.add_argument("--resume")
    p.add_argument(
        "--init-weights",
        help="Strict model-only warm start; new optimizer and scheduler",
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--no-amp", action="store_true", help="FP32 diagnostic; only with --smoke"
    )
    args = p.parse_args()
    cfg = load_cfg(args.cfg)
    tc = cfg["train"]
    if args.resume and args.init_weights:
        p.error("--resume and --init-weights are mutually exclusive")
    if args.no_amp:
        if not args.smoke:
            p.error("--no-amp is for --smoke; set train.amp in YAML for full training")
        tc["amp"] = False
    dev = args.device if args.device is not None else tc["device"]
    ids = parse_device_ids(dev)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world == 1 and len(ids) > 1 and not args.smoke:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, ids))
        argv = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(ids)}",
            "-m",
            "train",
            "--cfg",
            args.cfg,
            "--device",
            ",".join(map(str, ids)),
        ]
        if args.resume:
            argv += ["--resume", args.resume]
        if args.init_weights:
            argv += ["--init-weights", args.init_weights]
        os.execvpe(sys.executable, argv, env)
    if world > 1:
        idx = local if os.environ.get("CUDA_VISIBLE_DEVICES") else ids[local]
        torch.cuda.set_device(idx)
        device = torch.device("cuda", idx)
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    else:
        device = select_device(ids[0] if ids else "cpu")
    try:
        set_seed(tc["seed"] + rank, tc.get("deterministic", False))
        bs = 1 if args.smoke else tc["batch"] // world
        acc = 1 if args.smoke else tc["accumulate"]
        if not args.smoke and (tc["batch"] % world or bs < 1):
            raise ValueError("Global batch must be divisible by world size")
        net = Detector(
            cfg,
            pretrained=not bool(args.resume or args.init_weights),
            verbose=rank == 0,
        ).to(device)
        if args.init_weights:
            load_model_weights(net, args.init_weights, cfg)
            if rank == 0:
                print(
                    "[INIT] strict model-only warm start:",
                    args.init_weights,
                    flush=True,
                )
        opt = torch.optim.SGD(
            net.parameters(),
            lr=tc["lr0"],
            momentum=tc["momentum"],
            weight_decay=tc["weight_decay"],
            nesterov=True,
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda e: (
                tc["lrf"]
                + (1 - tc["lrf"])
                * (1 + math.cos(math.pi * min(e, tc["epochs"]) / tc["epochs"]))
                / 2
            ),
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(tc["amp"] and device.type == "cuda"),
            init_scale=tc.get("amp_init_scale", 32.0),
        )
        run = Path(cfg["output"]["project"]) / cfg["output"]["name"]
        start = 0
        best = -1.0
        if args.resume:
            ck = load_model_weights(net, args.resume, cfg)
            if "optimizer" not in ck:
                raise ValueError(
                    "No optimizer state. Use --init-weights for a new run."
                )
            for key in ("loss", "augment"):
                if cfg[key] != ck["config"][key]:
                    raise ValueError(f"Resume mismatch: {key}")
            for key in (
                "lr0",
                "lrf",
                "momentum",
                "weight_decay",
                "optimizer",
                "epochs",
                "batch",
                "accumulate",
                "amp",
            ):
                if tc[key] != ck["config"]["train"][key]:
                    raise ValueError(f"Resume mismatch: {key}")
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            start = ck["epoch"] + 1
            best = ck["best"]
            if start >= tc["epochs"]:
                raise ValueError("This run has already finished")
            # Native E2ELoss may maintain internal training schedule; restored below after creation.
            criterion_state = ck.get("criterion_state")
        else:
            criterion_state = None
        if (
            not args.smoke
            and not args.resume
            and (run / "weights" / "last.pt").exists()
        ):
            raise FileExistsError(
                f"{run} already exists; use --resume or new output.name"
            )
        if rank == 0 and not args.smoke:
            run.mkdir(parents=True, exist_ok=True)
            (run / "config.json").write_text(
                json.dumps(cfg, indent=2, ensure_ascii=False)
            )
        tr, sampler = make_loader(
            cfg, "train", bs, 0 if args.smoke else tc["workers"], rank, world
        )
        va = (
            None
            if args.smoke
            else make_loader(
                cfg, "val", tc["val_batch"], tc["val_workers"], rank, world
            )[0]
        )
        # Initialize native loss after .to(device), before DDP, so no lazy model state change.
        net.detector.criterion = E2ELoss(net.detector)
        if args.smoke and net.use_acri:
            net.acri.cfg = dict(net.acri.cfg, assist_prob=1.0)
        if criterion_state:
            for key, value in criterion_state.items():
                setattr(net.detector.criterion, key, value)
        model = (
            DDP(
                net,
                device_ids=[device.index],
                broadcast_buffers=False,
                find_unused_parameters=True,
            )
            if world > 1
            else net
        )
        print(
            f"[Detector TRAIN] rank={rank}/{world} device={device} batch/rank={bs} accumulate={acc} epochs={tc['epochs']} start={start}",
            flush=True,
        )
        best_epoch = ck.get("best_epoch") if args.resume else None
        smoke_clean = 0
        for e in range(start, tc["epochs"]):
            epoch_lr = float(opt.param_groups[0]["lr"])
            epoch_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            net.set_epoch(e)
            model.train()
            opt.zero_grad(set_to_none=True)
            sums = {}
            steps = 0
            skips = 0
            if sampler:
                sampler.set_epoch(e)
            bar = tqdm(tr, desc=f"Detector {e + 1}/{tc['epochs']}", disable=rank != 0)
            for bi, batch in enumerate(bar):
                batch = preprocess_batch(batch, device)
                window_start = bi // acc * acc
                window = min(acc, len(tr) - window_start)
                boundary = (bi - window_start + 1 == window) or args.smoke
                sync = model.no_sync() if world > 1 and not boundary else nullcontext()
                with sync:
                    with autocast_context(device, tc["amp"]):
                        loss, stats = model(batch)
                    valid = torch.isfinite(loss.detach()).to(torch.int32)
                    if world > 1:
                        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                    if not bool(valid):
                        raise FloatingPointError(
                            f"Non-finite forward loss at epoch {e + 1} batch {bi}: {stats}"
                        )
                    scaler.scale(loss / window).backward()
                grad_modules = [
                    ("aopf_query_grad_norm", "query"),
                    ("aopf_key_grad_norm", "key"),
                ]
                if net.use_aopf:
                    for key in [k for k, _ in grad_modules] + ["aopf_grad_steps"]:
                        stats[key] = loss.detach().new_zeros(())
                if boundary:
                    scaler.unscale_(opt)
                    if hasattr(net.aopf, "query"):
                        for key, modname in grad_modules:
                            gg = [
                                p.grad.detach().float().norm()
                                for p in getattr(net.aopf, modname).parameters()
                                if p.grad is not None
                            ]
                            gn = (
                                torch.stack(gg).norm()
                                if gg
                                else loss.detach().new_zeros(())
                            )
                            stats[key] = torch.where(
                                torch.isfinite(gn), gn, torch.zeros_like(gn)
                            )
                        stats["aopf_grad_steps"] = loss.detach().new_ones(())
                    # Reject non-finite gradients before clipping can overwrite evidence.
                    local_good = True
                    try:
                        torch.nn.utils.clip_grad_norm_(
                            net.parameters(), tc["grad_clip"], error_if_nonfinite=True
                        )
                    except RuntimeError as exc:
                        if "non-finite" not in str(exc).lower():
                            raise
                        local_good = False
                        _report_bad_grads(net, rank, e, bi, scaler.get_scale())
                    good = torch.tensor(
                        int(local_good), device=device, dtype=torch.int32
                    )
                    if world > 1:
                        dist.all_reduce(good, op=dist.ReduceOp.MIN)
                    if bool(good):
                        scaler.step(opt)
                        scaler.update()
                    else:
                        skips += 1
                        if scaler.is_enabled():
                            prev = scaler.get_scale()
                            next_scale = max(prev / 2, 1.0)
                            scaler.update(new_scale=next_scale)
                            print(
                                f"[AMP BACKOFF] rank={rank} epoch={e + 1} batch={bi + 1} scale={prev:g}->{next_scale:g} local_finite={local_good}; optimizer step skipped",
                                flush=True,
                            )
                        else:
                            raise FloatingPointError(
                                "Non-finite gradient with AMP disabled; see [NONFINITE GRAD]"
                            )
                    opt.zero_grad(set_to_none=True)
                for key, val in stats.items():
                    sums[key] = sums.get(key, 0.0) + float(val.detach())
                steps += 1
                if rank == 0 and bi % 15 == 0:
                    post = dict(
                        det=f"{float(stats['det']):.3f}",
                        proposal=f"{float(stats['proposal']):.3f}",
                        roi=f"{float(stats['roi_px']):.0f}",
                    )
                    if net.use_aopf:
                        post["transfer"] = f"{float(stats['aopf_p3_update_ratio']):.4f}"
                    bar.set_postfix(**post)
                if args.smoke:
                    smoke_clean = smoke_clean + 1 if bool(good) else 0
                    if smoke_clean >= 3:
                        print(
                            "[SMOKE PASS] 3 consecutive finite optimizer steps",
                            flush=True,
                        )
                        return
                    if bi >= 11 or bi + 1 == len(tr):
                        raise FloatingPointError(
                            "Smoke requires 3 consecutive finite updates and at least 3 samples"
                        )
            if skips and skips >= math.ceil(len(tr) / acc):
                raise RuntimeError("All optimizer steps skipped")
            sched.step()
            crit = net.detector.criterion
            # Preserve the branch's training convention: native criterion without manual schedule update.
            if world > 1:
                keys = sorted(sums)
                v = torch.tensor(
                    [sums[key] for key in keys] + [steps],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(v)
                sums = {
                    key: float(v[i] / v[-1].clamp_min(1)) for i, key in enumerate(keys)
                }
                # Synchronize BN buffers before disjoint validation. Avoid DDP forward on uneven shards.
                for buf in net.buffers():
                    dist.broadcast(buf, src=0)
            else:
                sums = {key: v / max(steps, 1) for key, v in sums.items()}
            if "aopf_grad_steps" in sums:
                for key in ("aopf_query_grad_norm", "aopf_key_grad_norm"):
                    sums[key] /= max(sums["aopf_grad_steps"], 1e-12)
                report_levels(sums, dict(sums))
            train_seconds = time.perf_counter() - epoch_start
            gpu_mem = (
                torch.cuda.max_memory_reserved(device) / 1024**3
                if device.type == "cuda"
                else 0.0
            )
            val_start = time.perf_counter()
            report = (
                evaluate(net, va, device, cfg, rank, world)
                if (e + 1) % tc["val_interval"] == 0
                else None
            )
            val_seconds = time.perf_counter() - val_start
            if rank == 0:
                _pretty_epoch(
                    e,
                    cfg,
                    sums,
                    report,
                    epoch_lr,
                    train_seconds,
                    gpu_mem,
                    val_seconds,
                    skips,
                )
                improve = report is not None and report["AP5095"] > best
                if improve:
                    best = report["AP5095"]
                    best_epoch = e + 1
                if best_epoch is not None:
                    print(
                        f"[BEST] AP50:95={best:.6f} at epoch={best_epoch}", flush=True
                    )
                # The only native loss state we persist is simple schedule values, not criterion tensors/models.
                cs = {
                    key: v
                    for key, v in vars(crit).items()
                    if isinstance(v, (int, float, bool))
                    and key
                    in (
                        "updates",
                        "one2many",
                        "one2one",
                        "o2m",
                        "o2o",
                        "total_epochs",
                        "epochs",
                    )
                }
                ck = dict(
                    architecture=net.architecture,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    scaler=scaler.state_dict(),
                    criterion_state=cs,
                    epoch=e,
                    best=best,
                    best_epoch=best_epoch,
                    config=cfg,
                )
                atomic_save(ck, run / "weights" / "last.pt")
                if improve:
                    atomic_save(ck, run / "weights" / "best.pt")
                with (run / "history.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                epoch=e + 1,
                                train=sums,
                                val=report,
                                best=best,
                                best_epoch=best_epoch,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
            if world > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def val_main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default=DEFAULT_CFG)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--plots", action="store_true")
    p.add_argument(
        "--save-dir",
        default=None,
        help="Evaluation output folder; default is the current v7 experiment directory",
    )
    p.add_argument("--diagnostic", choices=MODES, default="full")
    p.add_argument(
        "--son-lean",
        action="store_true",
        help="Use optimized 27 Full evaluation without attention maps",
    )
    p.add_argument(
        "--son-chunk",
        type=int,
        default=None,
        help="ROI chunk with --son-lean (default 8)",
    )
    args = p.parse_args()
    if args.son_chunk is not None and not args.son_lean:
        p.error("--son-chunk requires --son-lean")
    if args.son_lean:
        if args.son_chunk is None:
            args.son_chunk = 8
        if args.son_chunk < 1 or args.diagnostic != "full":
            p.error("SON Lean requires positive chunk and full mode")
    if args.batch < 1 or args.workers < 0 or args.warmup < 0:
        p.error("Invalid batch, workers or warmup")
    if "shuffl" in args.diagnostic and args.batch < 2:
        p.error("Shuffling requires batch >=2")
    cfg = load_cfg(args.cfg)
    device = select_device(args.device)
    net = Detector(cfg, pretrained=False).to(device)
    ck = load_model_weights(net, args.weights, cfg)
    net.eval()
    net.set_epoch(ck["epoch"])
    if net.use_aopf:
        net.aopf.diagnostic_mode = args.diagnostic
    elif args.diagnostic != "full":
        p.error("Diagnostics require AOPF")
    print("[STRICT LOADED]", args.weights, "epoch", ck["epoch"] + 1)
    loader, _ = make_loader(cfg, args.split, args.batch, args.workers)
    out = (
        Path(args.save_dir)
        if args.save_dir
        else Path(cfg["output"]["project"])
        / cfg["output"]["name"]
        / "evaluation"
        / args.split
        / (Path(args.weights).stem + "_" + args.diagnostic)
    )
    if args.son_lean:
        from engine.son_lean_eval import evaluate_lean, validate_lean

        validate_lean(net, args)
        out = out / ("son_lean_chunk" + str(args.son_chunk))
    out.mkdir(parents=True, exist_ok=True)
    if args.son_lean:
        report = evaluate_lean(
            evaluate,
            net,
            loader,
            device,
            cfg,
            args,
            ck["epoch"],
            plots=out / "previews" if args.plots else None,
            benchmark=True,
            warmup=args.warmup,
        )
    else:
        report = evaluate(
            net,
            loader,
            device,
            cfg,
            plots=out / "previews" if args.plots else None,
            benchmark=True,
            warmup=args.warmup,
        )
    for key in ("P", "R", "AP50", "AP75", "AP5095"):
        print(f"{key} (%): {100 * report[key]:.4f}")
    # PRINT_COMPLEXITY_AFTER_AP
    params = report.get("params_M")
    fps = report.get("FPS")
    flops = report.get("FLOPs_G")

    if params is not None:
        print(f"Params (M): {params:.4f}")
    if fps is not None:
        print(f"FPS: {fps:.4f}")
    if flops is not None:
        print(f"FLOPs (G): {flops:.4f}")

    # FULL_FLOPS_AFTER_AP
    full_flops = report.get("Full_FLOPs_G")
    if full_flops is not None:
        print(f"Full FLOPs (G): {full_flops:.4f}")

    report.update(
        checkpoint=str(Path(args.weights).resolve()),
        split=args.split,
        batch=args.batch,
        device=str(device),
        diagnostic=args.diagnostic,
        warmup=args.warmup,
        amp=bool(device.type == "cuda" and cfg["train"]["amp"]),
        FPS_definition="Synchronized predict with NMS per RGB-T pair, excludes loading and preprocessing",
    )
    report.setdefault("inference_backend", "reference")
    print(json.dumps({k: v for k, v in report.items() if k != "counts"}, indent=2))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("[SAVED]", out)
