# 第7组：基于26_Sigma的进一步超参数实验

# 第8组：ACRI 区域尺度优化实验

conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42_Next/run_group8.sh \
  train 41 42 43 \
  > logs/HP27_Next_Group8_seed42.log 2>&1 &
echo $! > pid/HP27_Next_Group8_seed42.pid
tail -F logs/HP27_Next_Group8_seed42.log

conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 nohup bash configs/experiments/HP27_seed42_Next/run_group8.sh \
  test 41 42 43 \
  > logs/HP27_Next_Group8_test_seed42.log 2>&1 &
echo $! > pid/HP27_Next_Group8_test_seed42.pid
tail -F logs/HP27_Next_Group8_test_seed42.log