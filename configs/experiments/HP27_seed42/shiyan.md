# python -u summarize_hp27_seed42.py

# 第1组：AOPF 搜索范围与路由
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 07 08 21 22 09 10 \
  > logs/HP27_AOPF_Group1_seed42.log 2>&1 &
echo $! > pid/HP27_AOPF_Group1_seed42.pid
tail -f logs/HP27_AOPF_Group1_seed42.log

# 第2组：AOPF 空间先验与注意力温度
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 23 24 25 26 27 28 29 30 \
  > logs/HP27_AOPF_Group2_seed42.log 2>&1 &
echo $! > pid/HP27_AOPF_Group2_seed42.pid
tail -f logs/HP27_AOPF_Group2_seed42.log

# 第3组：ACRI 区域尺度调节
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 01 15 16 02 03 17 18 04 \
  > logs/HP27_ACRI_Group3_seed42.log 2>&1 &
echo $! > pid/HP27_ACRI_Group3_seed42.pid
tail -f logs/HP27_ACRI_Group3_seed42.log

# 第4组：AOPF 补充实验
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=0 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 19 20 11 12 \
  > logs/HP27_AOPF_Group4_seed42.log 2>&1 &
echo $! > pid/HP27_AOPF_Group4_seed42.pid
tail -f logs/HP27_AOPF_Group4_seed42.log

# 第5组：AOPF 注意力头数
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 31 32 33 \
  > logs/HP27_AOPF_Group5_seed42.log 2>&1 &
echo $! > pid/HP27_AOPF_Group5_seed42.pid
tail -f logs/HP27_AOPF_Group5_seed42.log

# 第6组：ACRI CMI Token 数量
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 34 35 36 37 \
  > logs/HP27_ACRI_Group6_seed42.log 2>&1 &
echo $! > pid/HP27_ACRI_Group6_seed42.pid
tail -f logs/HP27_ACRI_Group6_seed42.log

# 验证
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7
mkdir -p logs pid
LOG="logs/HP27_finished_test_seed42_GPU${GPU}_$(date +%Y%m%d_%H%M%S).log"
CUDA_VISIBLE_DEVICES="$GPU" nohup python -u - > "$LOG" 2>&1 <<'PY' &
import os
import json
import subprocess
import sys
import yaml
from pathlib import Path
cfg_dir = Path("configs/experiments/HP27_seed42")
ready = []
skipped = []
failed = []
print(f"[GPU] Physical GPU: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
for cfg in sorted(cfg_dir.glob("[0-9][0-9]_*.yaml")):
    try:
        c = yaml.safe_load(cfg.read_text())
        run = Path(c["output"]["project"]) / c["output"]["name"]
        epochs = int(c["train"]["epochs"])
        weights = run / "weights/best.pt"
        history = run / "history.jsonl"

        if not weights.is_file() or not history.is_file():
            skipped.append(cfg.stem)
            continue

        completed = {
            int(json.loads(line)["epoch"])
            for line in history.read_text().splitlines()
            if line.strip()
        }

        if not set(range(1, epochs + 1)).issubset(completed):
            skipped.append(cfg.stem)
            continue

        ready.append((cfg, weights))

    except Exception as e:
        print(f"[SKIP] {cfg.stem}: {e}")
        skipped.append(cfg.stem)
print("=" * 60)
print(f"已完成训练，待测试: {len(ready)} 个")
for cfg, _ in ready:
    print("  ", cfg.stem)
print(f"未完成或未训练: {len(skipped)} 个")
for name in skipped:
    print("  ", name)
print("=" * 60)
for i, (cfg, weights) in enumerate(ready, 1):
    print(f"\n[TEST {i}/{len(ready)}] {cfg.stem}", flush=True)
    cmd = [
        sys.executable, "-u", "val.py",
        "--cfg", str(cfg),
        "--weights", str(weights),
        "--split", "test",
        "--device", "0",
        "--batch", "4",
        "--workers", "4",
        "--warmup", "10",
        "--plots",
    ]
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"[SUCCESS] {cfg.stem}", flush=True)
    else:
        failed.append(cfg.stem)
        print(f"[FAILED] {cfg.stem}", flush=True)

print("\n" + "=" * 60)
print(f"测试成功: {len(ready) - len(failed)}/{len(ready)}")
print(f"测试失败: {failed}")
print(f"跳过实验: {skipped}")
print("=" * 60)
sys.exit(1 if failed else 0)
PY
echo $! > "pid/HP27_finished_test_seed42_GPU${GPU}.pid"
echo "GPU: $GPU"
echo "PID: $(cat pid/HP27_finished_test_seed42_GPU${GPU}.pid)"
echo "LOG: $LOG"
tail -F "$LOG"