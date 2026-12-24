#!/usr/bin/env python3
# python -u summarize_hp27_seed42.py
"""Summarize complete HP27 single-factor experiments using validation history and existing evaluation summaries."""
import argparse
import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import yaml

GROUPS = (
    ("Beta", "uncertainty_margin", [1,2,15,16], ["acri.uncertainty_margin"]),
    ("Context", "context", [3,4,17,18], ["acri.context"]),
    ("Tau", "range_softness", [5,6,13,14], ["acri.range_softness"]),
    ("Radius", "same-level radius P3/P4/P5", [7,8,19,20], ["aopf."+p+".radius" for p in ("p3","p4","p5")]),
    ("Route", "routing_temperature", [9,10,11,12], ["aopf.routing_temperature"]),
    ("CrossRadius", "cross_level_radius", [21,22], ["aopf.cross_level_radius"]),
    ("Sigma", "spatial_sigma P3/P4/P5/cross", [23,24,25,26], ["aopf."+p+".spatial_sigma" for p in ("p3","p4","p5")]+["aopf.cross_level_sigma"]),
    ("Attn", "temperature", [27,28,29,30], ["aopf.temperature"]),
    ("Heads", "attention heads", [31,32,33], ["aopf.heads"]),
    ("Tokens", "CMI tokens", [34,35,36,37], ["acri.tokens"]),
)
ID_GROUP = {n:g for g in GROUPS for n in g[2]}
# Metric policy: detector metrics/coverage are fractions in the source JSON.
# Export these as percent. Preserve all other diagnostic values in source units.
ACCURACY = ("P", "R", "F1", "AP50", "AP75", "AP5095")
COVERAGE = (
    "rgb_top1_coverage", "rgb_topk_coverage", "tir_prior_coverage",
    "tir_square_coverage", "joint_coverage", "roi2_exclusive_coverage",
    "tir_hypothesis_coverage", "tir_valid_ratio", "roi_min_fraction",
    "roi_max_fraction", "roi_near_min_fraction", "roi_near_max_fraction",
    "roi_lt480_fraction", "roi_480_640_fraction", "roi_ge640_fraction",
    "rgb_same_center_ratio", "tir_same_center_ratio", "rgb_duplicate_index_ratio",
)
PERCENT = set(ACCURACY + COVERAGE)
ROI = (
    "mean_rgb_roi_px", "mean_tir_roi_w", "mean_tir_roi_h",
    "mean_roi_count", "detection_views_per_image", "rgb_center_distance_px",
    "tir_center_distance_px", "rgb_pair_iou", "tir_pair_iou",
    "tir_association_similarity", "native_iou_conditional", "native_iou_top1_all",
    "images", "eligible_rois", "valid_pairs", "total_rgb_gt",
)
PERF = (
    "params_M", "FPS", "ms_per_pair_from_FPS", "FLOPs_G",
    "Full_FLOPs_G", "MACs_G", "seconds", "FLOPs_profile_pairs",
    "FLOPs_method", "Full_FLOPs_definition", "FPS_definition",
)
AOPF = (
    "aopf_sampling_ratio_mean",
    *(f"aopf_{level}_{metric}" for level in ("p3","p4","p5") for metric in (
        "update_ratio_mean", "query_valid_mean", "target_mass", "prior_mass",
        "uniform_mass", "gain_prior", "gain_uniform", "reachable_fraction",
        "route_p3_mean", "route_p4_mean", "route_p5_mean", "residual_alpha_mean",
    )),
)
PROTO = ("inference_backend","device","batch","warmup","amp","son_chunk",
         "diagnostic","checkpoint","checkpoint_epoch")
METRICS = ACCURACY+COVERAGE+ROI+PERF+AOPF
SOURCE_FIELDS = ("status", "path", "note", "protocol", *PROTO, *METRICS)

def load(p):
    c=yaml.safe_load(p.read_text(encoding="utf-8"))
    c.pop("traincc",None)
    return c

def without_output(c):
    c=copy.deepcopy(c)
    c.pop("output",None)
    return c

def val_at(c,path):
    x=c["model"]
    for k in path.split("."):x=x[k]
    return x

def assign(c,path,value):
    x=c["model"]
    *parts,k=path.split(".")
    for p in parts:x=x[p]
    x[k]=value

def value_str(c,paths):
    return "/".join(str(val_at(c,p)) for p in paths)

def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def scalar(v):
    return v is None or isinstance(v,(str,bool)) or finite(v)

def derived(report):
    # Avoid interpreting original missing fields as zero.
    d=dict(report)
    p,r=d.get("P"),d.get("R")
    if finite(p) and finite(r) and 0<=p<=1 and 0<=r<=1:
        d["F1"]=2*p*r/(p+r) if p+r else 0.0
    fps=d.get("FPS")
    if finite(fps) and fps>0:d["ms_per_pair_from_FPS"]=1000/fps
    return d

def scaled(key,value):
    if key in PERCENT:
        return 100*value if finite(value) else None
    return value if scalar(value) else None

def inspect(root,p,c,id,group,values):
    run=(root/c["output"]["project"]/c["output"]["name"]).resolve()
    weight=run/"weights/best.pt"
    row=dict(id=f"{id:02d}",group=group,values=values,config=str(p),
             status="pending",run=str(run),weights=str(weight),
             epochs_expected=c["train"]["epochs"],epochs_done=0)
    hist=run/"history.jsonl"
    if not hist.is_file():
        row["status"]="missing history"
        return row
    try:
        actual=json.loads((run/"config.json").read_text(encoding="utf-8"))
        if actual!=c:raise ValueError("saved config.json differs from YAML")
        records=[json.loads(s) for s in hist.read_text(encoding="utf-8").splitlines() if s.strip()]
        if not records:raise ValueError("empty history")
        epochs=[r["epoch"] for r in records]
        row["epochs_done"]=max(epochs)
        if epochs!=list(range(1,len(epochs)+1)):
            raise ValueError("duplicated or missing epochs")
        candidates=[r for r in records if isinstance(r.get("val"),dict) and finite(r["val"].get("AP5095"))]
        if not candidates:raise ValueError("no validation records")
        best=max(candidates,key=lambda r:r["val"]["AP5095"])
        last=records[-1]
        if best["epoch"]!=last.get("best_epoch") or not math.isclose(best["val"]["AP5095"],last.get("best",float("nan")),rel_tol=0,abs_tol=1e-9):
            raise ValueError("history best does not agree with recorded best_epoch/best")
        if not weight.is_file() or weight.stat().st_size==0:raise ValueError("missing best.pt")
        row.update(best_epoch=best["epoch"],_history_path=str(hist),_history=derived(best["val"]),_train=best.get("train") or {})
        if len(epochs)!=c["train"]["epochs"]:
            row["status"]="incomplete training" if len(epochs)<c["train"]["epochs"] else "unexpected epochs"
        else:
            row["status"]="complete"
        for k in METRICS:
            row["val_"+k]=scaled(k,row["_history"].get(k))
        # Preserve v1 columns for existing analysis scripts.
        for k in ("P","R","AP50","AP75","AP5095","rgb_top1_coverage","rgb_topk_coverage","joint_coverage","mean_rgb_roi_px","mean_tir_roi_w"):
            row[k]=row["val_"+k]
    except (ValueError,KeyError,TypeError,OSError) as e:
        row["status"]=str(e)
    return row

def read_report(p):
    raw=json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw,dict):raise ValueError("summary must be an object")
    return derived(raw)

def protocol(report):
    # Benchmark protocol is an audit label; same label alone cannot prove identical GPU load.
    keys=("inference_backend","device","batch","warmup","amp","son_chunk","FPS_definition")
    return " | ".join(f"{k}={report.get(k,'unknown')}" for k in keys)

def infer_backend(p,report):
    if report.get("inference_backend"):return str(report["inference_backend"])
    return "son_lean" if any("son_lean" in part for part in p.parts) else "unknown"

def check_report(p,report,row,split,root):
    if report.get("split")!=split:return "wrong or missing split"
    if report.get("diagnostic")!="full":return "diagnostic mode is not full"
    if not row.get("weights"):return "no expected checkpoint"
    weight=Path(row["weights"])
    saved=report.get("checkpoint")
    if not isinstance(saved,str) or not saved:return "summary does not record checkpoint path"
    saved=(root/Path(saved)).resolve()
    if saved!=weight.resolve():return "different checkpoint"
    if not weight.is_file():return "expected checkpoint missing"
    if p.stat().st_mtime_ns<weight.stat().st_mtime_ns:
        return "summary older than current best.pt"
    epoch=report.get("checkpoint_epoch")
    if epoch is not None and row.get("best_epoch") is not None and epoch!=row["best_epoch"]:
        return "checkpoint epoch mismatch"
    if not finite(report.get("AP5095")) or not (0<=report["AP5095"]<=1):
        return "missing or invalid AP5095"
    for k in ("P","R","AP50","AP75"):
        v=report.get(k)
        if v is not None and (not finite(v) or not 0<=v<=1):return "invalid "+k
    # Records can still be shown for an interrupted run, but do not rank that run.
    if "_history" not in row:return "unverified training history/config"
    return "matched"

def collect_evaluations(root,row,extra,backend_pref):
    """Find existing summaries only. No inference, training or modifications of runs."""
    run=row.get("run")
    if not run:return []
    results=[]
    for split,prefix in (("val","val_eval"),("test","test")):
        split_entries=[]
        directory=Path(run)/"evaluation"/split
        paths=set(directory.rglob("summary.json")) if directory.is_dir() else set()
        # Custom --save-dir summaries are indexed by their recorded checkpoint and split.
        paths.update(extra.get((row.get("weights"),split),()))
        matches=[]
        for path in sorted(paths,key=str):
            entry=dict(id=row["id"],group=row["group"],values=row.get("values",""),
                       split=split,path=str(path),selected=False,training_status=row["status"])
            try:
                report=read_report(path)
                report["inference_backend"]=infer_backend(path,report)
                status=check_report(path,report,row,split,root)
                entry.update(status=status,protocol=protocol(report),_report=report,
                             _mtime=path.stat().st_mtime_ns)
                for key in (*PROTO,*METRICS):entry[key]=scaled(key,report.get(key))
                if status=="matched":matches.append(entry)
            except (OSError,ValueError,TypeError,KeyError) as e:
                entry.update(status="read error: "+str(e))
            results.append(entry)
            split_entries.append(entry)
        if backend_pref!="auto":
            matches=[m for m in matches if m.get("inference_backend")==backend_pref]
        if not matches:
            row[prefix+"_status"]="missing summary" if not paths else "no matched summary for requested backend"
            if split_entries:
                row[prefix+"_note"]=" | ".join(sorted({e["status"] for e in split_entries}))
            continue
        # Choose backend by protocol, then newest saved summary, NEVER highest test accuracy.
        # In auto mode prefer reference, then other backends. Do not mix silently.
        winner=max(matches,key=lambda m:(m.get("inference_backend")=="reference" if backend_pref=="auto" else False,m["_mtime"],m["path"]))
        winner["selected"]=True
        row[prefix+"_status"]="matched"
        row[prefix+"_path"]=winner["path"]
        row[prefix+"_protocol"]=winner["protocol"]
        if row["status"]!="complete":row[prefix+"_note"]="training not complete; excluded from ranking"
        elif winner.get("inference_backend")!="reference":row[prefix+"_note"]="non-reference backend; compare only matching protocols"
        for key in (*PROTO,*METRICS):
            row[prefix+"_"+key]=winner.get(key)
    return results

def extras_index(root,extra_dirs):
    extras={}
    seen=set()
    for directory in extra_dirs:
        directory=(root/directory).resolve()
        candidates=[directory] if directory.is_file() else list(directory.rglob("summary.json"))
        for path in candidates:
            path=path.resolve()
            if path in seen:continue
            seen.add(path)
            try:
                d=read_report(path)
                name=d.get("checkpoint");split=d.get("split")
                if isinstance(name,str) and split in ("val","test"):
                    extras.setdefault((str((root/Path(name)).resolve()),split),set()).add(path)
            except (OSError,ValueError,TypeError):
                print(f"[EXTRA] Ignoring unreadable summary {path}")
    return extras

def save(path,rows,fields):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(fields)),extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)

def flatten(item,prefix=""):
    if isinstance(item,dict):
        for k,v in item.items():yield from flatten(v,f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(item,list):
        for i,v in enumerate(item):yield from flatten(v,f"{prefix}[{i}]")
    elif scalar(item):
        yield prefix,item

def long_metrics(row,source,path,report,selected,status,split):
    for key,value in flatten(report):
        unit="percent" if key in PERCENT and source!="train_at_best" else "source"
        if key in ("params_M","FLOPs_G","Full_FLOPs_G","MACs_G"):unit="M" if key=="params_M" else "G"
        elif key=="FPS":unit="pairs/s"
        elif key=="ms_per_pair_from_FPS":unit="ms/pair"
        elif key=="seconds":unit="s"
        elif key.endswith("_px") or key in ("mean_tir_roi_w","mean_tir_roi_h"):unit="px"
        yield dict(id=row["id"],group=row["group"],values=row.get("values",""),
                   split=split,source=source,selected=selected,status=status,
                   path=path,metric=key,value=scaled(key,value) if unit=="percent" else value,
                   unit=unit,raw_value=value)

def fmt(v):
    return f"{v:.3f}" if finite(v) else "-"

def total_fields():
    return ["id","group","values","status","epochs_done","epochs_expected","best_epoch"]+[
        f"{prefix}_{k}" for prefix in ("val","test","val_eval") for k in
        (METRICS if prefix=="val" else SOURCE_FIELDS)
    ]+["val_delta_vs_full_pp","delta_vs_full_pp","test_delta_vs_full_pp",
       "test_delta_comparable","test_minus_val_pp","test_same_protocol_as_full",
       "config","run","weights","P","R","AP50","AP75","AP5095",
       "rgb_top1_coverage","rgb_topk_coverage","joint_coverage","mean_rgb_roi_px","mean_tir_roi_w"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--base-cfg",type=Path,help="Optional original seed42 Full YAML if HP27 00 is not complete")
    p.add_argument("--margin",type=float,default=.2,help="Practical improvement in AP50:95 percentage points, not a significance threshold")
    p.add_argument("--backend",choices=["auto","reference","son_lean"],default="auto",
                   help="auto prefers reference, else newest matching report; never selects by test AP")
    p.add_argument("--extra-eval-dir",type=Path,action="append",default=[],
                   help="Additional directory containing summary.json (or one explicit summary JSON)")
    a=p.parse_args()
    if not finite(a.margin) or a.margin<0:p.error("--margin must be finite and >=0")
    root=a.root.resolve();d=root/"configs/experiments/HP27_seed42"
    base_path=d/"00_Full.yaml"
    ref=load(base_path)
    if ref["train"]["seed"]!=42:raise ValueError("Expected seed 42")
    base=inspect(root,base_path,ref,0,"Full","default")
    if base["status"]!="complete":
        fallback=(root/(a.base_cfg or Path("configs/experiments/AOPF/27_AOPF_EQ640_Full_seed42.yaml"))).resolve()
        if fallback.is_file():
            other=load(fallback)
            if without_output(other)==without_output(ref):
                trial=inspect(root,fallback,other,0,"Full","default (external)")
                if trial["status"]=="complete":
                    base=trial
                    print("[BASE] Using matched external Full; confirm identical code, strict mode and training protocol.")
            else:print(f"[BASE] External Full config differs; not used: {fallback}")
    rows=[base]
    for id in range(1,38):
        paths=list(d.glob(f"{id:02d}_*.yaml"))
        g,_,_,keys=ID_GROUP[id]
        if len(paths)!=1:
            rows.append(dict(id=f"{id:02d}",group=g,status="missing or ambiguous YAML"));continue
        path=paths[0];c=load(path);value=value_str(c,keys)
        expected=copy.deepcopy(ref)
        for key in keys:assign(expected,key,val_at(c,key))
        row=inspect(root,path,c,id,g,value)
        if without_output(expected)!=without_output(c):
            row["status"]="other parameters differ from Full"
        rows.append(row)
    extras=extras_index(root,a.extra_eval_dir)
    evaluations=[]
    for r in rows:evaluations.extend(collect_evaluations(root,r,extras,a.backend))
    full_ok=base["status"]=="complete"
    for r in rows:
        if full_ok and r["status"]=="complete":
            r["val_delta_vs_full_pp"]=r["AP5095"]-base["AP5095"]
            r["delta_vs_full_pp"]=r["val_delta_vs_full_pp"]
        if finite(r.get("test_AP5095")) and finite(r.get("val_AP5095")):
            r["test_minus_val_pp"]=r["test_AP5095"]-r["val_AP5095"]
        if r["status"]=="complete" and full_ok and r.get("test_status")==base.get("test_status")=="matched":
            r["test_same_protocol_as_full"]=r.get("test_protocol")==base.get("test_protocol")
            # Record the observed delta even for a different protocol, but flag it.
            r["test_delta_vs_full_pp"]=r["test_AP5095"]-base["test_AP5095"]
            r["test_delta_comparable"]=(r.get("test_inference_backend")==base.get("test_inference_backend") and
                 r.get("test_amp")==base.get("test_amp") and r.get("test_batch")==base.get("test_batch") and
                 r.get("test_diagnostic")==base.get("test_diagnostic") and r.get("test_son_chunk")==base.get("test_son_chunk"))
    complete=sorted((r for r in rows if r["status"]=="complete"),key=lambda r:-r["AP5095"])
    pending=[r for r in rows if r["status"]!="complete"]
    tested=sorted((r for r in complete if r.get("test_status")=="matched"),key=lambda r:-r["test_AP5095"])
    print(f"\n[COMPLETE] {len(complete)}/38; matched tests for completed runs {len(tested)}/38; baseline={base['status']}")
    print(" ID  Group        Value                    ValAP     TestP    TestR    TestAP50 TestAP75 TestAP     FPS  ParamsM  FullGFLOPs")
    for r in complete:
        print(f"{r['id']:>3}  {r['group']:<12} {r['values']:<24} {fmt(r.get('val_AP5095')):>8} "+
              " ".join(f"{fmt(r.get('test_'+k)):>9}" for k in ("P","R","AP50","AP75","AP5095","FPS","params_M","Full_FLOPs_G")))
    if pending:
        print("\n[UNFINISHED / EXCLUDED FROM RANKING]")
        for r in pending:print(r["id"],r["group"],r["status"],f"({r.get('epochs_done','?')} epochs)")
    missing=[r for r in complete if r.get("test_status")!="matched"]
    if missing:
        print("\n[MISSING / UNMATCHED TEST SUMMARIES]")
        for r in missing:print(r["id"],r["group"],r.get("test_status","missing"),r.get("test_note",""))
    summaries=[]
    print("\n[GROUP-WISE WINNERS] recommendations based on validation only")
    test_fields=("P","R","F1","AP50","AP75","AP5095","FPS","ms_per_pair_from_FPS","params_M","FLOPs_G","Full_FLOPs_G","MACs_G","rgb_topk_coverage","joint_coverage","mean_rgb_roi_px","mean_tir_roi_w","inference_backend","protocol","status","path")
    for g,desc,ids,keys in GROUPS:
        candidates=[r for r in complete if r["group"]==g]
        if full_ok:candidates.append(base)
        done=sum(r["group"]==g for r in complete)
        final=full_ok and done==len(ids)
        tested_group=[r for r in candidates if r.get("test_status")=="matched"]
        result=dict(group=g,parameter=desc,status="complete" if final else "provisional",
                    variants_done=done,variants_expected=len(ids),default=value_str(ref,keys),
                    tested_variants=sum(r["group"]==g for r in tested_group),base_test_status=base.get("test_status"))
        def getvalue(r):
            return value_str(ref,keys) if r["id"]=="00" else r["values"]
        if candidates:
            winner=max(candidates,key=lambda r:(r["AP5095"],r["id"]=="00"))
            result.update(best_id=winner["id"],best_value=getvalue(winner),best_AP5095=winner["AP5095"],delta_pp=winner.get("delta_vs_full_pp"))
            for k in ACCURACY:result["val_winner_val_"+k]=winner.get("val_"+k)
            for k in test_fields:result["val_winner_test_"+k]=winner.get("test_"+k)
            if full_ok and final:
                prefer=winner["id"]!="00" and winner["AP5095"]-base["AP5095"]>a.margin
                chosen=winner if prefer else base
                result.update(recommended_id=chosen["id"],recommended_value=getvalue(chosen),
                              recommended_val_AP5095=chosen.get("val_AP5095"))
                for k in test_fields:result["recommended_test_"+k]=chosen.get("test_"+k)
        if tested_group:
            tw=max(tested_group,key=lambda r:(r["test_AP5095"],r["id"]=="00"))
            result.update(test_best_id=tw["id"],test_best_value=getvalue(tw),test_best_val_AP5095=tw.get("val_AP5095"))
            for k in test_fields:result["test_winner_test_"+k]=tw.get("test_"+k)
        summaries.append(result)
        print(f"{g:<12} {done}/{len(ids)} {result['status']:<11} val_best={result.get('best_id','-')} val_AP={fmt(result.get('best_AP5095'))} "+
              f"test_best={result.get('test_best_id','-')} test_AP={fmt(result.get('test_winner_test_AP5095'))} recommend={result.get('recommended_id','-')}")
    out=root/"runs/aopf"/("HP27_seed42_summary_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    fields=total_fields()
    save(out/"all_experiments.csv",complete+pending,fields)
    save(out/"test_ranking.csv",tested,fields)
    group_fields=["group","parameter","status","variants_done","variants_expected","default","tested_variants","base_test_status",
                  "best_id","best_value","best_AP5095","delta_pp","recommended_id","recommended_value","recommended_val_AP5095",
                  "test_best_id","test_best_value","test_best_val_AP5095"]
    group_fields+=["val_winner_val_"+k for k in ACCURACY]
    group_fields+=[prefix+k for prefix in ("val_winner_test_","recommended_test_","test_winner_test_") for k in test_fields]
    save(out/"group_winners.csv",summaries,group_fields)
    save(out/"evaluation_details.csv",evaluations,["id","group","values","split","selected","training_status","status","path","protocol",*PROTO,*METRICS])
    details=[]
    for r in rows:
        if "_history" in r:
            details.extend(long_metrics(r,"history_best",r["_history_path"],r["_history"],True,r["status"],"val"))
            details.extend(long_metrics(r,"train_at_best",r["_history_path"],r["_train"],True,r["status"],"train"))
    for e in evaluations:
        if "_report" in e:
            details.extend(long_metrics(e,"summary",e["path"],e["_report"],e["selected"],e["status"],e["split"]))
    save(out/"all_metrics.csv",details,["id","group","values","split","source","selected","status","path","metric","value","unit","raw_value"])
    # Also retain a verbatim-value JSON archive of parsed metric dictionaries.
    with (out/"report_details.json").open("w",encoding="utf-8") as f:
        json.dump({"experiments":rows,"evaluations":evaluations,"group_winners":summaries},f,ensure_ascii=False,indent=2,allow_nan=False)
    notes="""HP27 seed42
all_experiments.csv: one row per planned experiment, validation-best history and existing test / standalone validation summaries.
group_winners.csv: validation group winner, recommendation, observed test group winner. Test winner is descriptive only.
test_ranking.csv: test AP ranking of completed runs with a matched summary. This is descriptive, not model selection.
evaluation_details.csv: every discovered evaluation summary, including alternate backends and stale/mismatched summaries with status.
all_metrics.csv: all parsed scalar values, including nested counts and ACRI/AOPF diagnostics. raw_value preserves source units.
report_details.json: full parsed reports and associated metadata.
P/R/F1/AP and specified ROI coverage/fraction fields: percent. Remaining ratios/diagnostics: source units.
F1 is derived from reported P and R. ms_per_pair_from_FPS is 1000/FPS, a throughput-equivalent time at the recorded batch size, not single-image latency.
FPS: compare only the same inference backend, device, batch, AMP, warmup and runtime conditions. Device ID does not prove hardware identity.
FLOPs_G is the original THOP estimate; Full_FLOPs_G is the operator estimate. Both are reported as saved; missing values are blank.
A test report is matched using its recorded split, full diagnostic mode, best.pt path, modification time and checkpoint epoch when available. The original summary does not always contain a checkpoint hash. A copied or updated best.pt may require re-evaluation.
Auto mode prefers reference, then most recent matching report, regardless of AP. Use --backend reference or --backend son_lean to restrict.
Group recommendations use completed validation histories and the specified margin only. No inference or training is launched.
"""
    (out/"README.txt").write_text(notes,encoding="utf-8")
    print(f"\n[SAVED] {out}")
    print("P/R/AP and coverage fields are percentages; deltas are percentage points.")
    print("FPS and FLOPs are read from the selected saved summary. Blank fields are missing, not zero.")
    print("For comparable FPS, check inference_backend, GPU, batch, warmup, AMP and runtime load.")
    print("Group recommendations remain validation-based.")

if __name__=="__main__":main()
