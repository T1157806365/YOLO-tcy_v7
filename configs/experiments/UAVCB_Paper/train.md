# 第2组：整体模块消融 ✔️

conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 bash configs/experiments/UAVCB_Paper/02_Overall/start.sh train

GPU=0 bash configs/experiments/UAVCB_Paper/02_Overall/start.sh test

# 第3组：证明 ACRI 的提升不只来自高分辨率
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 bash configs/experiments/UAVCB_Paper/03_Resolution/start.sh train

GPU=0 bash configs/experiments/UAVCB_Paper/03_Resolution/start.sh test

# 第4组：ACRI 内部结构消融 ✔️
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 bash configs/experiments/UAVCB_Paper/04_ACRI/start.sh train

GPU=0 bash configs/experiments/UAVCB_Paper/04_ACRI/start.sh test

# 第5组：AOPF 内部结构消融 ✔️
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 bash configs/experiments/UAVCB_Paper/05_AOPF/start.sh train

GPU=0 bash configs/experiments/UAVCB_Paper/05_AOPF/start.sh test

# 第7组：跨分辨率适应能力
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
GPU=7 bash configs/experiments/UAVCB_Paper/07_CrossResolution/start.sh train

GPU=0 bash configs/experiments/UAVCB_Paper/07_CrossResolution/start.sh test

# 一键验证
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
mkdir -p logs pid
GPU=0 nohup bash -c '
set -e
D=configs/experiments/UAVCB_Paper
bash "$D/02_Overall/test.sh"
bash "$D/03_Resolution/test.sh"
bash "$D/04_ACRI/test.sh"
bash "$D/05_AOPF/test.sh"
bash "$D/07_CrossResolution/test.sh"
echo "ALL TESTS FINISHED"
' > logs/UAVCB_Paper_All_test_seed42.log 2>&1 &
echo $! > pid/UAVCB_Paper_All_test_seed42.pid
tail -F logs/UAVCB_Paper_All_test_seed42.log