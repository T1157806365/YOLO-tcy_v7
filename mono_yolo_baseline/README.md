# 单模态 YOLO 检测基线（独立训练包）

在 YOLO-tcy_v7 根目录运行。模型结构、数据配置和单模态训练入口已包含在工程中，预训练权重按需从本地导入。

## 训练

```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7
python -m mono_yolo_baseline.train --model yolo26s --dataset uavcb --modality rgb --imgsz 640 --device 5,6 --batch 32 --dry-run
python -u -m mono_yolo_baseline.train --model yolo26s --dataset uavcb --modality rgb --imgsz 640 --device 5,6 --batch 32
```

去掉 `--dry-run` 开始真实训练。默认 100 epochs、关闭早停、SGD、cosine LR、官方本地预训练权重。`batch` 是全部卡的总 batch，需整除卡数；`nbs` 为 Ultralytics 名义 batch，不是固定 accumulate。`workers` 为每个训练进程的 worker 数。原生 DDP 自动启动，不要外套 torchrun 或 CUDA_VISIBLE_DEVICES 与物理编号混用。若环境已屏蔽 GPU，device 应用当前可见编号。

支持任意可被本机 Ultralytics 加载的 detection `.pt`，或者从本地 detection YAML 随机初始化。不保证每个 YOLO 历史系列/型号均有可用权重或兼容实现。默认预训练直接采用 `.pt` 内的网络结构；`--scratch` 使用本地 YAML。路径规则：`configs/weights/yolo26/yolo26s.pt`，`configs/models/yolo26/yolo26s.yaml`。非标准名字、路径可指定 `--weights /path/model.pt` 或 `--model-yaml /path/model.yaml`。检测类别由数据集决定。TIR 使用原生 YOLO 图像加载器（通常将单通道热红外图像读成3通道）；不处理原始辐射温度数据或双模态配对。

修改 `config.yaml` 或用命令行覆盖。另存自己的 YAML 可 `--cfg path.yaml`，缺省字段与默认配置合并。RGB/TIR 数据集配置的实际 `path/train/val/test/names` 由 Ultralytics 读取；目录/标注必须符合其要求。

```bash
# LRDD RGB 1920；高分辨率 batch 需实测
python -u -m mono_yolo_baseline.train --model yolo26m --dataset lrdd --modality rgb --imgsz 1920 --device 5,6 --batch 4
# LRDD RGB 3840，先 smoke
python -u -m mono_yolo_baseline.train --model yolo26m --dataset lrdd --modality rgb --imgsz 3840 --device 5,6 --batch 2 --smoke
# TIR 640
python -u -m mono_yolo_baseline.train --model yolo26m --dataset lrdd --modality tir --imgsz 640 --device 5,6 --batch 32
# 自定义数据集
python -u -m mono_yolo_baseline.train --model yolo11s --data configs/datasets/my-RGB.yaml --modality rgb --imgsz 960 --device 0,1 --batch 16
# 不使用预训练
python -u -m mono_yolo_baseline.train --model yolo26s --scratch --dataset uavcb --modality rgb --imgsz 640 --device 5,6 --batch 32
```

`--smoke` 为 1 epoch、训练集2%（完整 val），仅测试流程。高分辨率特别是3840可能 OOM，batch=2 并非保证。使用 `--name` 命名新实验，已存在的目录会拒绝覆盖。默认不自动跑 test。断点续训使用仍含优化器状态的未完成 `last.pt`：`python -m mono_yolo_baseline.train --resume mono_yolo_baseline/runs/<run>/weights/last.pt --device 5,6`。已完整训练或被 strip optimizer 的权重不能作为严格 resume；不同配置应新开实验。

## 后台运行

```bash
mkdir -p mono_yolo_baseline/logs mono_yolo_baseline/pid
nohup python -u -m mono_yolo_baseline.train --model yolo26s --dataset uavcb --modality rgb --imgsz 640 --device 5,6 --batch 32 > mono_yolo_baseline/logs/UAVCB_RGB_26s_640.log 2>&1 &
echo $! > mono_yolo_baseline/pid/UAVCB_RGB_26s_640.pid
tail -f mono_yolo_baseline/logs/UAVCB_RGB_26s_640.log
```

## 验证 / 测试

```bash
python -u -m mono_yolo_baseline.val --weights mono_yolo_baseline/runs/yolo26s_uavcb_rgb_640_100e_bs32_seed0_pt/weights/best.pt --dataset uavcb --modality rgb --imgsz 640 --split test --device 6 --batch 4
python -m mono_yolo_baseline.summary
```

验证使用单卡，训练支持单/多卡。若未指定 `--imgsz`，优先使用 checkpoint 同一运行目录的 `args.yaml`，否则配置默认值。未显式选择数据时优先沿用 checkpoint 运行的 data。建议正式测试显式传入数据集、模态及分辨率。输出 P/R/AP50/AP75/AP50:95、Params(M)、原生 speed 和纯推理 FPS 估计。纯推理 FPS 不含加载、预处理、后处理，不能直接与 双模态 FPS 等同。训练曲线、best.pt/last.pt、args.yaml 由官方 trainer 保存；完成后附 baseline_resolved/provenance YAML。`evaluation/` 保存每次测试的 JSON 及官方图表，`summary` 汇总 CSV。

## 公平对比注意

默认训练使用固定方形输入、水平翻转和亮度扰动，关闭 mosaic 和 mixup，训练 100 轮。正式论文应统一数据划分、初始化来源、训练轮次、种子、评价坐标和指标定义，并说明 batch/累计梯度、数据增强、warmup、原生验证矩形策略及 NMS/End2End 差异。更改分辨率使用同一固定输入尺寸贯穿训练与测试；3840 指方形 letterbox，并非3840×2160矩形输入。不同 Ultralytics 版本可能改变参数或内部行为，请固定版本。预训练默认开启，也可关闭进行从头训练对照。

官方接口：https://docs.ultralytics.com/modes/train/ 和 https://docs.ultralytics.com/modes/val/

权重和数据需在本机准备。自测命令为 python -m mono_yolo_baseline.self_test。多卡训练请在服务器上验证。
