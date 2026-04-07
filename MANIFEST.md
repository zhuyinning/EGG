# 改进版程序包清单 (Manifest)

本文件夹 (`improved`) 包含了针对 128 通道 EEG 数据集的所有改进代码、配置文件及运行结果。

## 1. 核心代码
- **`config.py`**: 全局配置文件。**注意**：请在使用前修改 `RAW_DATA_PATH` 为您本地的数据路径。
- **`train_model.py`**: 改进后的模型训练主程序，适配了新数据集的标签和图像路径。

## 2. 预处理代码 (`preprocess/`)
- **`step1_clean_improved.py`**: 数据清洗。支持读取 .mat 文件，自动提取 Fp1 通道。
- **`step2_window_improved.py`**: 窗口切分。
- **`step3_make_images_improved.py`**: 图像生成。生成符合论文标准的波形图，支持断点续传。

## 3. 结果解释与可视化 (`explain/`)
- **`explain_best_per_subject.py`**: 生成单个被试的热力图 (Grad-CAM)。
- **`explain_group_level.py`**: 生成组平均热力图。
- **`results_128ch/`**: 存放生成的单个被试热力图示例。

## 4. 运行结果 (`results/`)
- **`HC_mean_CAM.png`**: 健康组平均热力图。
- **`MDD_mean_CAM.png`**: 抑郁组平均热力图。
- **`Diff_CAM_MDD_minus_HC.png`**: 两组差异热力图。

## 5. 模型文件
- **`best_model_128ch.pth`**: 在大数据集上训练好的最佳模型权重。

## 6. 文档
- **`README.md`**: 详细的改进说明和操作指南。
- **`implementation_plan.md`**: 具体的实施计划记录。

## 目前所用模型为ResNet50, 冻结1–3层，训练第四层和fc层，做二分类；同时增加了正则化，在 fc 层前加入 dropout，减少过拟合
- 后续可加入数据增强
- 使用 EfficientNet 替代 ResNet50
- 使用 ResNet50 全训练（不冻结层1–3）
