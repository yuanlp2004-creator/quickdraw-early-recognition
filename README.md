# 画到第几笔可以认出来？

在 [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) 的十类动物草图上，比较卷积网络、视觉 Transformer 和 Qwen3.5-2B 的早期识别能力。每画完一笔，模型只能看到当前已有的笔迹。系统可以立即猜测，也可以等下一笔，最迟在第八笔或绘图结束时作答。

**宽 CNN 和 Qwen+LoRA 的截止准确率相差 0.19 个百分点，首笔准确率则相差 2.91 个百分点。** 在另外 6,000 张只看第一笔的草图上，宽 CNN 的准确率为 52.90%，Qwen+LoRA 为 50.45%。

## 模型比较

下表使用相同的 10,000 张测试图和随机种子 101。首笔和截止两列采用固定作答时机，最后两列采用等待价值策略，根据多看一笔预计能减少的误答风险来决定是否继续等待。

| 模型 | 首笔准确率 | 截止准确率 | 平均作答笔数 | 测试误答率 |
| --- | ---: | ---: | ---: | ---: |
| 宽 CNN | 53.34% | 87.31% | 2.387 | 17.56% |
| 等规模 ViT | 49.66% | 79.37% | 3.376 | 19.98% |
| ViT-Tiny 改型 | 51.46% | 82.37% | 2.739 | 19.72% |
| Qwen3.5-2B + LoRA | 50.43% | 87.50% | 2.500 | 18.35% |

策略在验证集上按 18% 的目标误答率选择参数，测试误答率可能超过该值。等规模 ViT 在该种子下的统一阈值未达到目标，沿用了 19.65% 的经验上限。不同模型的作答笔数需要结合误答率一起看。

可以直接查看 [逐笔识别与配对区间](results/paired_recognition.csv)、[作答策略差异](results/paired_stopping.csv) 和 [训练开销](results/training_cost.csv)。策略明细按模型分为 [CNN](results/scale_policies.csv)、[ViT](results/vit_policies.csv) 和 [Qwen](results/qwen_2b-101/policies.csv)。

## 不训练模型，直接核验

在仓库根目录使用 Python 3.11。只需 NumPy 和 CPU 即可复算存档预测，无需下载草图或模型。

```sh
python -m pip install numpy==1.26.4
python verify_study.py
```

脚本先核对 [文件校验清单](SHA256.json)，再用 8 组模型运行的逐图预测复算 8 个观察阶段的准确率和 4 种策略的误答率、作答笔数。它还会复核独立首笔实验，并检查最终测试、首笔复核和首笔续训三组样本编号是否互斥。全部通过时，最后一行显示 `OK`。

如需重新计算按类别分层的 5,000 次配对自助抽样区间、训练耗时和模型对比图，先在一份工作副本中运行以下命令。脚本会更新部分 CSV，并在本地创建 `paper/figures` 和 `paper/tables`。中文图表建议使用微软雅黑或 Noto Sans CJK。

```sh
python -m pip install -r requirements.txt
python report_training.py
python report_qwen.py
python report_models.py
```

## 代码与数据

| 位置 | 内容 |
| --- | --- |
| [data/](data/) | 数据源版本、采样窗口、分区信息和校验值 |
| [prepare_data.py](prepare_data.py) 和其他 `prepare_*.py` | 按草图编号划分样本，逐笔生成只含可见轨迹的输入 |
| [train.py](train.py)、[train_scaled.py](train_scaled.py)、[train_vit.py](train_vit.py) | 小 CNN、宽 CNN、等规模 ViT 与 ViT-Tiny 改型的训练 |
| [视觉模型测试/](视觉模型测试/) | Qwen 下载校验、语言侧 LoRA 训练、逐笔评测、分类头和视觉侧适配实验 |
| [waiting_value.py](waiting_value.py)、[scaled_study.py](scaled_study.py) | 等待收益评估、阈值选择和冻结策略的测试 |
| [results/](results/) | 各次训练配置与日志、预测分数、逐图作答、统计表和配对区间 |

实验共采样 127,000 张不同草图。主对照使用 80,000 张训练图和 10,000 张测试图，独立首笔复核另取 6,000 张。首笔续训的 4,000 张来自原训练集。原始数据由 Google 发布，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。实验对原始轨迹进行了抽样、分区、前缀截取和栅格化。

仓库保留采样清单和预测结果，不含原始草图、栅格缓存、模型权重或训练断点。以下步骤用于从数据开始重跑。

## 从头训练

使用独立的仓库副本，先将其中的 `results` 改名为 `results-archive`，以免训练程序复用存档结果。以下命令按 Windows PowerShell 编写。原实验使用 RTX 5060、Python 3.11 和 CUDA 12.8 版 PyTorch。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.27.1 peft==0.22.0 accelerate==1.16.0
```

### 1. 采样、训练 CNN 和选择作答策略

数据脚本从 Google Cloud Storage 读取公开笔迹。训练、模型选择、策略选择与最终测试使用不同的样本分区。

```powershell
python prepare_data.py
python train.py
python train.py --mode terminal --seeds 101 202 303
python evaluate.py
python prepare_confirmation.py
python followup.py
python prepare_value_data.py
python waiting_value.py
python prepare_scale_data.py
python train_scaled.py
python scaled_study.py
python report.py
```

### 2. 微调并评测 Qwen

[下载脚本](视觉模型测试/download_qwen.py) 通过 hf-mirror.com 下载固定版本的 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，并校验约 4.55 GB 的底座权重。首次微调冻结底座，更新秩为 8 的语言侧 LoRA 和十分类头。每张训练图只取一个前缀。

```powershell
python '视觉模型测试/download_qwen.py' --size 2B
python '视觉模型测试/train_qwen.py'
python '视觉模型测试/evaluate_qwen.py'
python report_qwen.py
```

### 3. 比较 ViT 并复核首笔表现

```powershell
python prepare_replication.py
python train_vit.py --arch vit_matched --seeds 101 202 303
python train_vit.py --arch vit_tiny --seeds 101
python evaluate_vit.py
python '视觉模型测试/first_stroke.py'
python report_models.py
python report_training.py
python verify_study.py --new-run --check-raw
```

`--new-run` 复核新运行的内部一致性，允许新值与存档不同。`--check-raw` 额外读取 50 个采样文件，检查独立复核的 6,000 张图与此前 121,000 张图是否有重复。重训时硬件和计算库差异可能改变数值。完成训练后，还可使用 `report_case.py` 回放单图决策，使用 `report_design.py` 绘制专题图。
