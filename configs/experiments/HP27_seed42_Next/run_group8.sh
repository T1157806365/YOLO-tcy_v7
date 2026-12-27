#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=configs/experiments/HP27_seed42_Next
action=${1:-check}
if (( $# )); then shift; fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 V7_STRICT_REPRO=1
# Verify the new experiments against the local, unchanged 26_Sigma1p2 base.
check_configs() {
 python - <<'PY_CHECK'
from pathlib import Path
import copy
import yaml

root = Path("configs/experiments")
base = yaml.safe_load((root / "HP27_seed42/26_Sigma1p2.yaml").read_text())
base.pop("traincc", None)
m = base["model"]
a = m["aopf"]
ref = (
    m["use_acri"] is True and m["use_aopf"] is True
    and m["local_input"] == 640
    and m["acri"]["tokens"] == 32
    and m["acri"]["uncertainty_margin"] == 2.0
    and a["temperature"] == 0.15
    and a["cross_level_radius"] == 1
    and a["cross_level_sigma"] == 1.2
    and [a[k]["spatial_sigma"] for k in ("p3","p4","p5")] == [2.4,1.2,1.2]
    and [a[k]["radius"] for k in ("p3","p4","p5")] == [2,1,1]
    and base["train"]["seed"] == 42
    and base["train"]["epochs"] == 100
    and m["acri"]["context"] == 4.0
    and m["acri"]["margin_px"] == 48.0
    and base["output"]["project"] == "runs/aopf"
)
if not ref:
    raise SystemExit("26_Sigma1p2 基础参数不符合预期，停止。请核对源 YAML。")
experiments = {
    "41_Sigma_Beta3": {"acri.uncertainty_margin": 3.0},
    "42_Sigma_Context3": {"acri.context": 3.0},
    "43_Sigma_Margin32": {"acri.margin_px": 32.0},
}
for tag, diff in experiments.items():
    cfg = yaml.safe_load((root / "HP27_seed42_Next" / (tag + ".yaml")).read_text())
    cfg.pop("traincc", None)
    cfg["train"].pop("device", None)
    expected = copy.deepcopy(base)
    expected["train"].pop("device", None)
    for key, value in diff.items():
        obj = expected["model"]
        *prefix, last = key.split(".")
        for k in prefix:
            obj = obj[k]
        obj[last] = value
    expected["output"]["name"] = f"yolo26s_UAVCB_HP27_Next_{tag}_100e_seed42"
    if cfg != expected:
        raise SystemExit(f"{tag}: 与本地 26_Sigma1p2 或预期单因素差异不一致，停止。")
    print(f"[OK] {tag}: {diff}")
PY_CHECK
}
case "$action" in
 check) check_configs; exit;;
 train|resume|val|test|smoke|show) ;;
 *) echo '用法 bash run_group8.sh check 或 bash run_group8.sh train|resume|val|test|smoke|show 41 42 43'; exit 2;;
esac
(( $# > 0 )) || { echo '请指定两位实验编号'; exit 2; }
check_configs
mkdir -p logs pid
for id in "$@"; do
 [[ $id =~ ^(41|42|43)$ ]] || { echo "仅支持 41 42 43"; exit 2; }
 files=("$dir"/"${id}"_*.yaml)
 [[ -f ${files[0]} && ${#files[@]} == 1 ]] || exit 2
 cfg=${files[0]}
 name=$(awk '/^output:/{on=1} on && /^  name:/{print $2; exit}' "$cfg")
 [[ $name == yolo26s_UAVCB_HP27_* ]] || exit 2
 run=runs/aopf/$name
 echo "[$action] $cfg"
 case "$action" in
 show) sed -n '/^traincc:/,/^model:/p' "$cfg";;
 smoke) python -u train.py --cfg "$cfg" --device "${GPU:-7}" --smoke;;
 train|resume)
  args=()
  if [[ $action == resume ]]; then
   [[ -s $run/weights/last.pt ]] || { echo '未找到 last.pt';exit 1; }
   args=(--resume "$run/weights/last.pt")
  elif [[ -e $run ]]; then echo "目录已存在，跳过 $run，请核对是否需要 resume"; continue; fi
  log=logs/$name.log
  python -u train.py --cfg "$cfg" --device "${GPU:-7}" "${args[@]}" >> "$log" 2>&1 &
  child=$!
  echo "$child" > "pid/$name.pid"
  echo "PID $child  日志 $log"
  wait "$child" || { tail -n 25 "$log";exit 1; }
  echo "[DONE] $cfg"
  ;;
 val|test)
  [[ -s $run/weights/best.pt ]] || { echo "未找到 $run/weights/best.pt";exit 1; }
  python -u val.py --cfg "$cfg" --weights "$run/weights/best.pt" --split "$action" --device "${GPU:-0}" --batch 4 --workers 4 --warmup 10 --plots 2>&1 | tee -a "logs/${name}_$action.log";;
 esac
done
