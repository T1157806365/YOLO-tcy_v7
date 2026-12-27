# 第7组：基于 26_Sigma 的进一步超参数实验

基准：configs/experiments/HP27_seed42/26_Sigma1p2.yaml
全组固定 Sigma = P3 2.4 / P4 1.2 / P5 1.2 / cross 1.2，ACRI CMI tokens = 32，seed42，100 epochs，训练参数完全继承基准。

| 编号 | 唯一改动（相对于 26_Sigma1p2） |
|---|---|
| 38 | model.aopf.p4.radius=2, model.aopf.p5.radius=2 |
| 39 | model.acri.uncertainty_margin=4.0 |
| 40 | model.aopf.temperature=0.3 |

在 YOLO-tcy_v7 根目录解压 ZIP（unzip -n，禁止覆盖已有文件），执行：
```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
bash configs/experiments/HP27_seed42_Next/run.sh check
mkdir -p logs pid
GPU=7 nohup bash configs/experiments/HP27_seed42_Next/run.sh train 38 39 40 \
  > logs/HP27_Next_Group7_seed42.log 2>&1 &
echo $! > pid/HP27_Next_Group7_seed42.pid
tail -F logs/HP27_Next_Group7_seed42.log
```
训练串行，不会覆盖已有的 runs/aopf 目录；如果已存在，会提示跳过，明确需要续训时使用 resume <ID>。
入口启动前比较本地 26 配置及三个新 YAML 的完整有效字段；任何非预期差异直接停止。
不修改 v7 模型源码、原 HP27_seed42 YAML 或训练结果。
所有 YAML 均有独立训练、验证、测试及可视化命令。
后续按验证集选模型。最终测试命令示例：
```bash
GPU=0 bash configs/experiments/HP27_seed42_Next/run.sh test 38 39 40
```
原 summarize_hp27_seed42.py 默认扫描的不是本文件夹，新的三组需另行汇总。
