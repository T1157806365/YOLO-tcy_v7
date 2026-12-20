#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=configs/experiments/HP27_seed42
action=${1:-check}
if (( $# )); then shift; fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 V7_STRICT_REPRO=1
case "$action" in
 check)
 python - <<'PY'
from pathlib import Path
from engine.config import load_cfg
import copy,csv,ast
d=Path("configs/experiments/HP27_seed42")
base=load_cfg()
base['train']['seed']=42
records=list(csv.reader((d/'results.csv').open(encoding='utf-8-sig')))[1:]
assert len(records)==len(list(d.glob('*.yaml')))==38
seen=set()
for tag,_,diff,name,*rest in records:
    c=load_cfg(d/(tag+'.yaml'))
    expected=copy.deepcopy(base)
    if tag!='00_Full':
        for change in diff.split(', '):
            key,v=change.split('=')
            o=expected['model']
            *keys,last=key.split('.')
            for k in keys:o=o[k]
            o[last]=ast.literal_eval(v)
    expected['output']['name']=name
    if c!=expected:raise SystemExit(tag+' 与本地 Full 或预期消融配置不同，请检查后再运行')
    assert name not in seen
    seen.add(name)
print('OK 38 份配置均通过本地检查')
PY
 exit;;
 train|resume|val|test|smoke|show) ;;
 *) echo '用法 bash run.sh check 或 bash run.sh train|resume|val|test|smoke|show 00 01 ...'; exit 2;;
esac
(( $# > 0 )) || { echo '请指定两位实验编号'; exit 2; }
mkdir -p logs pid
for id in "$@"; do
 [[ $id =~ ^[0-9]{2}$ ]] || exit 2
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
  ;;
 val|test)
  [[ -s $run/weights/best.pt ]] || { echo "未找到 $run/weights/best.pt";exit 1; }
  python -u val.py --cfg "$cfg" --weights "$run/weights/best.pt" --split "$action" --device "${GPU:-0}" --batch 4 --workers 4 --warmup 10 --plots 2>&1 | tee -a "logs/${name}_$action.log";;
 esac
done
