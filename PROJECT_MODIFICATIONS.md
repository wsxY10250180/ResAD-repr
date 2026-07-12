# 项目修改记录

本文档记录当前工作区相较于原始 Git 版本的主要修改，基线为当前仓库 `HEAD`。

## 功能修改

### 1. PRO/AUPRO 指标可用

- 在 `validate.py` 中将 `calculate_metrics(..., pro=False)` 改为 `pro=True`。
- 现在验证阶段会实际计算 `Pixel AUPRO`，不再返回 `-1` 占位值。
- 在 `utils.py` 中加固了 `calculate_aupro()`：
  - 处理无异常 mask、无正常背景、异常分数图全常数等边界情况。
  - 避免除零、NaN 或无效 FPR 范围导致异常。
  - AUPRO 结果保留 5 位小数。

### 2. Checkpoint 保存路径按实验配置区分

- 在 `main.py` 中修改 `checkpoint_path` 逻辑。
- 命令行传入的 `--checkpoint_path` 作为基础目录。
- 实际保存路径会自动拼接：

```text
{checkpoint_path}/{setting}/{train_ref_shot}shot
```

- 示例：

```text
./checkpoints/visa_to_mvtec/4shot
```

### 3. 训练耗时统计

- 在 `main.py`、`main_all.py`、`main_ib.py`、`main_ib_all.py` 中增加每个 epoch 的训练耗时统计。
- 训练耗时不包含验证耗时。
- 保存文件：

```text
{checkpoint_path}/training_time_measurements.csv
```

- CSV 字段：

```text
Epoch,Time_s
```

### 4. 推理耗时统计

- 在 `validate.py` 中增加每个测试 batch 的推理耗时统计。
- 统计范围包括模型推理前向过程，不包含完整验证流程中的指标计算、数据集构建和日志打印。
- 在四个主入口脚本中保存到：

```text
{checkpoint_path}/inference_time_measurements.csv
```

- CSV 字段：

```text
Epoch,Class Name,Num Ref Shot,Sample Index,Batch Size,Time_s,Time Per Image_s
```

### 5. 公共 CSV 和 CUDA 同步工具

- 在 `utils.py` 中新增：
  - `synchronize_if_cuda(device)`
  - `write_csv_header(path, header)`
  - `append_csv_rows(path, rows)`
- 用于训练耗时、推理耗时记录，以及 CUDA 场景下更准确地计时。

## 新增脚本

### 1. `sample_leaf_images.py`

新增独立数据采样脚本，用于从输入目录中每个叶子目录保留指定数量的图片，并输出到新目录。

主要功能：

- 输入源目录和输出目录。
- 对每个叶子目录最多保留 `--keep` 张图像。
- 默认按文件名排序取前 N 张。
- 支持 `--mode random --seed` 随机抽样。
- 支持 `--dry-run` 预览统计，不复制文件。
- 不修改源目录。

示例：

```bash
python sample_leaf_images.py --input-dir D:\dataset\mvtec --output-dir D:\dataset\mvtec_4shot --keep 4
```

### 2. `test.py`

新增独立测试脚本，用于加载 `main.py` 保存的 checkpoint 并执行标准测试流程。

主要功能：

- 输入 checkpoint 文件、实际 checkpoint 目录或基础 checkpoints 目录。
- 自动查找 `{setting}_checkpoints.pth`。
- 重建 `main.py` 对应的 WideResNet50-2、VQ、constraintor 和 flow estimators。
- 加载 checkpoint 后，对 `setting` 中的 unseen classes 执行测试。
- 输出 `Logps`、`BScores`、`Merged` 三组指标。
- 保存独立测试推理耗时：

```text
{checkpoint_dir}/test_inference_time_measurements.csv
```

- 可选保存异常分数图为 TIFF：

```bash
python test.py --save_score_maps ...
```

- 默认保存路径参考 BiSM 的结构：

```text
{checkpoint_dir}/anomaly_maps/seed={seed}/{class_name}/test/{anomaly_type}/{image_name}_merged.tiff
```

示例：

```bash
python test.py ^
  --setting visa_to_mvtec ^
  --test_dataset_dir D:\path\to\dataset ^
  --test_ref_feature_dir .\ref_features\w50\mvtec_4shot ^
  --checkpoint_dir .\checkpoints\visa_to_mvtec\4shot ^
  --device cuda:0
```

保存异常分数图：

```bash
python test.py ^
  --setting visa_to_mvtec ^
  --test_dataset_dir D:\path\to\dataset ^
  --test_ref_feature_dir .\ref_features\w50\mvtec_4shot ^
  --checkpoint_dir .\checkpoints\visa_to_mvtec\4shot ^
  --save_score_maps
```

## 新增辅助运行脚本

当前工作区存在以下未跟踪脚本：

- `c.sh`：示例性参考特征提取命令，包含 `sample_leaf_images.py` 和 `extract_ref_features.py` 的用法。
- `t.sh`：示例性训练命令，运行 `main.py` 并将日志重定向到 `logs/`。

这些脚本目前未被 Git 跟踪。

## 当前删除项

当前工作区显示以下文件相较于原项目被删除：

- `LICENSE`
- `README.md`
- `requirements.txt`

当前暂存区显示以下图片文件被删除：

- `figures/framework.jpg`
- `figures/motivation.jpg`

这些删除项是否保留需要进一步确认，避免误删项目文档、依赖说明和 README 展示图片。

## 当前未跟踪目录或文件

当前工作区还有以下未跟踪内容：

- `.idea/`
- `c.sh`
- `sample_leaf_images.py`
- `t.sh`
- `test.py`

其中 `sample_leaf_images.py` 和 `test.py` 是新增功能脚本；`.idea/` 通常是 IDE 配置目录。

## 已做的轻量验证

已对相关 Python 文件执行过语法检查：

```bash
python -m py_compile main.py main_all.py main_ib.py main_ib_all.py validate.py utils.py
python -m py_compile test.py
python sample_leaf_images.py --help
```

完整训练和完整测试尚未执行，因为需要实际数据集、参考特征和 checkpoint 环境。
