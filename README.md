# HW1: NumPy 实现三层 MLP 进行 EuroSAT 地表覆盖分类

本项目对应课程作业 `hw1.pdf`，使用 `NumPy` 从零实现三层多层感知机（MLP），完成 EuroSAT 遥感图像数据集上的地表覆盖分类任务。项目中不使用 PyTorch、TensorFlow、JAX 等带自动微分能力的深度学习框架，前向传播、反向传播、损失计算和参数更新均为手工实现。

## 仓库内容

```text
hw1_mlp/
  data.py
  error_analysis.py
  layers.py
  loss.py
  metrics.py
  model.py
  optimizer.py
  search.py
  test.py
  train.py
  utils.py
  visualize.py

tune_32_relu_768_256_momentum_dropout_aug_v2/
  figures/
  error_analysis/
  report_draft.md
  weight_observation.md

README.md
hw1.pdf
```

说明：

- 数据集 `EuroSAT_RGB/` 不包含在仓库中
- 训练好的模型权重不直接提交到 GitHub，而通过 Google Drive 提供下载

## 环境依赖

- Python 3.11
- numpy
- Pillow
- matplotlib

如果使用 `conda`，可参考以下方式创建环境：

```bash
conda create -y -n hw1_mlp python=3.11 numpy pillow matplotlib
conda activate hw1_mlp
```

如果使用 `pip`：

```bash
python3 -m pip install numpy Pillow matplotlib
```

## 数据集准备

将 EuroSAT RGB 数据集解压到仓库根目录，并保证目录结构如下：

```text
EuroSAT_RGB/
  AnnualCrop/
  Forest/
  HerbaceousVegetation/
  Highway/
  Industrial/
  Pasture/
  PermanentCrop/
  Residential/
  River/
  SeaLake/
```

## 训练

当前最佳实验配置如下：

- 输入尺寸：`32 x 32`
- 隐藏层维度：`768 -> 256`
- 激活函数：`ReLU`
- 优化器：`SGD + momentum`
- dropout：`0.2`
- 轻量数据增强：开启

训练命令：

```bash
python -m hw1_mlp.train \
  --image-size 32 \
  --epochs 20 \
  --batch-size 64 \
  --hidden-dim1 768 \
  --hidden-dim2 256 \
  --activation relu \
  --lr 0.006 \
  --lr-decay 0.95 \
  --weight-decay 0.0001 \
  --momentum 0.9 \
  --dropout 0.2 \
  --augmentation \
  --output-dir tune_32_relu_768_256_momentum_dropout_aug_v2
```

## 测试

将下载得到的模型权重放到本地任意位置后，运行：

```bash
python -m hw1_mlp.test \
  --checkpoint PATH_TO_DOWNLOADED/best_model.npz \
  --image-size 32
```

当前最优模型测试集准确率：

- `0.6854`

## 可视化

训练完成后，可生成 Loss 曲线、验证集 Accuracy 曲线以及第一层权重可视化：

```bash
python -m hw1_mlp.visualize \
  --history tune_32_relu_768_256_momentum_dropout_aug_v2/history.json \
  --checkpoint PATH_TO_DOWNLOADED/best_model.npz \
  --output-dir tune_32_relu_768_256_momentum_dropout_aug_v2/figures
```

## 错例分析

使用当前最优模型生成测试集代表性错例：

```bash
python -m hw1_mlp.error_analysis \
  --checkpoint PATH_TO_DOWNLOADED/best_model.npz \
  --output-dir tune_32_relu_768_256_momentum_dropout_aug_v2/error_analysis
```

## 结果文件

仓库中保留了本次作业最终报告相关文件，包括：

- 训练曲线图
- 第一层权重可视化图
- 错例分析图
- 权重观察说明
- 错例分析说明
- 实验报告草稿

## 模型权重下载

最佳模型权重请从 Google Drive 下载：

- `best_model.npz`：[Google Drive 下载链接](https://drive.google.com/file/d/1DMqDlCR3KQcSgbSU6x1aFme9LwPL4xo4/view?usp=sharing)

GitHub 仓库地址：

- [https://github.com/pesenteur/hw1.git](https://github.com/pesenteur/hw1.git)

## 报告与提交说明

实验报告中需要包含：

- GitHub 仓库链接
- 模型权重下载链接
- 训练 / 验证 Loss 曲线
- 验证集 Accuracy 曲线
- 第一层权重可视化与观察
- 错例分析

本仓库用于代码提交，最终 PDF 报告可基于：

- `tune_32_relu_768_256_momentum_dropout_aug_v2/report_draft.md`

进行排版导出。
