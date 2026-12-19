# YOLO-tcy_v7

双模态主模型为 YOLO26s + ACRI + 27 AOPF Full。代码取自 [backup-202612-19-best 的固定提交](https://github.com/T1157806365/YOLO-tcy_v6/tree/ebee3200b0db249fdc768bce1bf7c30251e3aae1)，只保留这一套双模态计算路径、它的消融开关和独立单模态基线。日常训练、验证和可视化无需 v6。

## 首次使用

在服务器的 tcy 环境中克隆仓库。已有本地 v7 目录时，请先确认工作区状态，避免覆盖本地实验配置。

~~~bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model
git clone https://github.com/T1157806365/YOLO-tcy_v7.git
cd YOLO-tcy_v7
python import27.py
~~~

导入程序从相邻的 YOLO-tcy_v6 目录读取文件，不会改动源目录。它只复制 configs/weights 下与现有模型 YAML 同名的预训练文件。全新双模态训练需要 configs/weights/yolo26/yolo26s.pt。只想复制预训练文件可用 `python import27.py --pretrain-only`。

如果存在 `../YOLO-tcy_v6/runs/aopf/yolo26s_UAVCB_27_AOPF_EQ640_Full_100e_seed0/weights/best.pt`，脚本会检查 27 Full 的配置，将融合层权重前缀从 naci. 改为 aopf. 后严格加载，再生成 `checkpoints/27_AOPF_EQ640_Full.pt`。源权重缺失会显示 [SKIP]。同名导入文件不会被覆盖。可另行运行 `python import27.py --weights /绝对路径/best.pt --out checkpoints/other.pt`。只导入可信的 PyTorch 文件。导入结果可验证、可视化和用 --init-weights 微调。恢复优化器状态需使用 v7 自己的 last.pt。

仓库不包含数据、权重、训练日志、历史预测或虚拟环境。数据路径沿用 configs/datasets 中的 UAV-CB 和 LRDD_v3 配置。如迁移机器，请修改对应文件内的 path。优先沿用训练 27 Full 时的 tcy 环境。新建环境可参考 requirements.txt，按服务器 CUDA 版本安装匹配的 PyTorch 与 torchvision。CPU 验证使用 Ultralytics 8.4.46。部分其他版本会改变 YOLO26 检测头输出，代码会检查 end2end。

## 双模态训练

所有命令均从 v7 根目录运行。省略 --cfg 时默认加载 `configs/experiments/AOPF/27_AOPF_EQ640_Full.yaml`。默认 GPU 7，100 轮，SGD，全局 batch 16，累积 2 步，初始学习率 0.005。训练中使用验证集 AP50:95 选取 best.pt。

~~~bash
python train.py --device 7 --smoke
~~~

短测试使用 3 次连续有效的优化器更新，不保存权重。通过后可启动正式训练。

~~~bash
CFG=configs/experiments/AOPF/27_AOPF_EQ640_Full.yaml
NAME=yolo26s_UAVCB_27_AOPF_EQ640_Full_100e_seed0
mkdir -p logs pid
nohup python -u train.py --cfg "$CFG" --device 7 > "logs/$NAME.log" 2>&1 &
echo $! > "pid/$NAME.pid"
tail -f "logs/$NAME.log"
~~~

Ctrl+C 退出日志跟踪。多卡训练可用 --device 0,1。全局 batch 需被卡数整除。中断后通过以下命令续训。

~~~bash
python -u train.py --device 7 --resume runs/aopf/yolo26s_UAVCB_27_AOPF_EQ640_Full_100e_seed0/weights/last.pt
~~~

## 验证与可视化

以下示例读取导入的最佳权重。新训练的模型请改用对应运行目录下的 weights/best.pt。

~~~bash
W=checkpoints/27_AOPF_EQ640_Full.pt
python -u val.py --weights "$W" --split test --device 7 --batch 4 --workers 4 --warmup 10 --plots
python -u val.py --weights "$W" --split test --device 7 --batch 4 --workers 4 --warmup 10 --son-lean --son-chunk 8
python -u visualize.py --weights "$W" --split test --device 7 --conf 0.25 --side 400 --indices 0 50 100 150 200
~~~

- 标准验证保留 AOPF 注意力及路由统计。SON Lean 只在完整模型验证时启用，关闭注意力诊断，并改变浮点运算顺序。两个结果分目录保存。论文对比请统一验证方式。
- --warmup 10 会在首批数据上额外预热 10 次，随后计时评估整个划分。FPS 按 RGB-T 图像对计，包含 predict 和跨 ROI NMS，排除加载与预处理。FLOPs_G 使用 THOP，Full_FLOPs_G 使用 ATen 估算，summary.json 会记录未计入的算子。
- --side 只调整拼图。visualizations 下每张图另存原图尺寸的 RGB、TIR、两边的原像素 ROI 裁剪和 annotations.json。绿色标注真值，黄色标注 RGB 检测结果。TIR 只画本模态真值。
- 训练写出 config.json、history.jsonl、weights/best.pt、weights/last.pt。验证在对应运行目录的 evaluation 下保存 summary.json 和可选预览。可用 --save-dir 指定其他评估或可视化目录。

## 模块消融

仓库已包含四份 YAML。Full 位于 `configs/experiments/AOPF/`，另外三份位于 `configs/experiments/ablations/`。每份配置顶部的 `traincc` 依次列出训练、测试和可视化命令，可分段复制到终端运行。训练默认使用 7 号卡，测试和可视化示例使用 0 号卡。Full 的测试示例启用 `--son-lean`，统一使用标准验证时请去掉该参数。

`python make_ablation.py` 可补齐缺失的消融配置并跳过已有文件。复制配置做新实验时，请同步修改 `output.name` 以及 `traincc` 中的配置、日志与权重路径。

| 配置 | model.use_acri | model.use_aopf | 双模态检测输入 | 融合 |
| --- | --- | --- | --- | --- |
| 27_AOPF_EQ640_Full.yaml | true | true | 2 对 640 ROI | AOPF |
| 27_Only_ACRI.yaml | true | false | 2 对 640 ROI | 掩码加法 |
| 27_Only_AOPF.yaml | false | true | 1 对 640 全图 | AOPF |
| 27_Base.yaml | false | false | 1 对 640 全图 | 直接加法 |

~~~bash
python make_ablation.py
python -u train.py --cfg configs/experiments/ablations/27_Only_ACRI.yaml --device 7
~~~

关闭 ACRI 会省略全局区域选择器，将高分辨率支路的输入尺寸设为 640，提议损失权重设为零。关闭 AOPF 不创建注意力参数。做结构消融请从相同的预训练来源重新训练，并在验证和可视化时使用对应的 --cfg。

- models/acri.py 负责双向语义交互、候选打分、自适应尺寸、互补选择和训练辅助。models/regions.py 负责热红外候选关联和原图采样。Full 使用 RGB 高分辨率 1920、语义 640、TIR 640，保留 Top-2。
- models/aopf.py 使用 RGB P3/P4/P5 查询共享 TIR 特征库。4 个头分别路由，Q/K 总维度 64，V 总维度 128，P3 半径 2，P4/P5 半径 1。RGB 保留残差，TIR 不额外降采样。特征尺寸依次为 80×80、40×40、20×20。
- 可在复制后的配置内改变 model.acri 和 model.aopf 的开关。验证时用 --diagnostic 可对同一权重做临时干预，具体模式见 python val.py --help。rgb_only 仅禁用融合处的热红外更新，前面的 ACRI 仍可使用 TIR。
- models/model.py 连接采集、特征融合和检测，engine/runner.py 负责训练、验证与指标，engine/son_lean_eval.py 负责可选加速。

## 单模态基线

保留 mono_yolo_baseline 下的 24 份配置、训练、验证、汇总和自测。具体命令见 [单模态说明](mono_yolo_baseline/README.md)。

~~~bash
python -m mono_yolo_baseline.train --cfg mono_yolo_baseline/configs/UAV-CB/uavcb_yolo26s_rgb_100e.yaml --device 7 --dry-run
python -m mono_yolo_baseline.self_test
~~~

## 无数据自测与验证范围

~~~bash
OMP_NUM_THREADS=2 python -m unittest -v tests.test_model
~~~

测试使用真实 YOLO26s 模型层和合成输入，覆盖四种组合、前向、反向和全无效掩码。整理时在 CPU 上用原分支随机初始化的 27 Full 检查了 1177 个模型状态条目，模型参数为 17,116,316。固定输入下两路裁剪、融合后的三层特征、检测头输出、总损失及抽查的 ACRI 和 AOPF 梯度最大绝对差均为 0。另以合成图像完成短训练、权重重载、两种验证、原图可视化和单模态验证。真实 UAV-CB 精度、GPU 吞吐率和多卡训练尚未在本环境复测。
