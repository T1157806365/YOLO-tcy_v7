#!/bin/bash
set -e

cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tcy

WAIT_PID=1838095

echo "[$(date)] 等待 GPU 7 进程 $WAIT_PID 结束..."

while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 30
done

echo "[$(date)] 进程 $WAIT_PID 已结束"
echo "等待10秒释放显存..."
sleep 10

echo "[$(date)] 开始 τ 消融实验"
echo "训练顺序：05 → 13 → 14 → 06"

GPU=7 nohup bash configs/experiments/HP27_seed42/run.sh \
  train 05 13 14 06 \
  > logs/HP27_Tau_seed42.log 2>&1 &

TRAIN_PID=$!

echo "$TRAIN_PID" > pid/HP27_Tau_seed42.pid
echo "训练队列 PID：$TRAIN_PID"

wait "$TRAIN_PID"

echo "[$(date)] 全部训练完成"
