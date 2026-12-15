<div align="center">
  <h1>GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment</h1>
  <p><strong><em>AAAI 2027 Main Technical Track</em></strong></p>
  <p>
    孙睿杰<sup>1</sup>,
    熊健<sup>1,†</sup>,
    陈鸣锴<sup>1</sup>
  </p>
  <p>
    <sup>1</sup> 南京邮电大学
    <br>
    <sup>†</sup> 通讯作者：熊健
  </p>
  <p>
    <a href="https://arxiv.org/abs/2612.21627"><img alt="arXiv 论文" src="https://img.shields.io/badge/Paper-arXiv-red"></a>
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/Language-English-blue"></a>
    <a href="./README_zh.md"><img alt="中文" src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87-red"></a>
  </p>
</div>

## 📢 动态

- **[2026-12-15]** 论文已在 [arXiv](https://arxiv.org/abs/2612.21627) 公开。
- **[2026-12-12]** GSIP-QA 源代码已公开。
- **[2026-12-01]** 论文被 **AAAI 2027** 接收。

## 📜 简介

GSIP-QA 是一种无参考 3D Gaussian Splatting 质量评价方法，通过显式建模相邻高斯基元之间的局部关系几何来预测感知质量。该方法引入 **Gaussian Relational Geometry (GRG)**，将局部关系实例组织为链式关系与闭环关系，并融合 GRG、渲染视图和原生高斯表征进行感知质量预测。

GSIP-QA 的整体框架如下图所示。

<p align="center">
  <img src="./assets/gsip-qa-framework.png" alt="GSIP-QA 整体框架" width="100%">
</p>
<p align="center"><em>GSIP-QA 整体框架。</em></p>

## 🌟 主要贡献

### 1. 📐 高斯关系几何

我们将 **GRG** 作为一种显式结构信息引入无参考 3DGS 质量评价。该信息与渲染视图外观和原生高斯属性互为补充。GRG 将相邻高斯基元之间的局部关系组织为链式关系与闭环关系。

### 2. 🧱 结构感知的关系建模

GRG 使用对数边长、无符号法向夹角和方向漂移分别描述空间间隔、相对朝向和方向演化。代表性关系选择、分类型聚合和结构化读出共同生成紧凑的样本级 GRG 表征。

### 3. 📊 GSIP-QA 质量预测

GSIP-QA 融合渲染视图、原生高斯和 GRG 表征进行感知质量预测。在 3DGS-QA 上的实验表明，GSIP-QA 在全部报告指标上均达到当前最佳性能。

## 💻 代码

[环境配置](#环境配置) · [准备数据](#准备数据) · [训练与评测](#训练与评测) · [单样本评分](#单样本评分) · [引用](#引用)

GSIP-QA 根据一份高斯 PLY 和 12 张渲染视图预测质量分数。[回归模型](gsipqa/model.py) 融合以下三路表征。

| 输入                      | 每个样本的表征                                      | 源码                         |
| ------------------------- | --------------------------------------------------- | ---------------------------- |
| 按相机顺序排列的 RGB 视图 | 12 × 768 维 CLIP 特征                              | [views.py](gsipqa/views.py)   |
| N 个高斯基元的属性        | `log(1 + N)` 和 128 维 N3-EMA 池化特征，共 129 维 | [native.py](gsipqa/native.py) |
| 局部链式关系与闭环关系    | 16 维高斯关系几何（GRG）统计量                      | [grg.py](gsipqa/grg.py)       |

## 环境配置

使用 Python 3.10–3.12，在仓库根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

### 渲染环境

如需从 PLY 文件渲染视图，请在同一环境中安装 [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 的两个 CUDA 扩展。

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/simple-knn
```

## 准备数据

下载 [3DGS-QA](https://huggingface.co/datasets/dyn2024/3DGS-QA)，将 PLY 文件放入 `data/3dgsqa/raw/`。

```text
data/3dgsqa/
├── metadata.xlsx
├── splits.csv
└── raw/<id>.ply
```

将原始评分表另存为 `metadata.xlsx`。

| 列名          | 内容                                               |
| ------------- | -------------------------------------------------- |
| `3DGS_name` | 不含扩展名的 PLY 文件名，对应目录中的 `<id>`     |
| `Content`   | 内容标识，同一物体或场景的不同重建结果使用相同标识 |
| `MOS`       | 数值型平均主观质量分数                             |

`prepare` 和 `train` 共用一份 `splits.csv`。表头为 `fold,sample_id,split`，`sample_id` 与 `3DGS_name` 对应。每折分为 `train`、`val` 和 `test` 三组。

### 渲染视图

如果已有 12 张视图，按相机顺序将它们命名为 `<id>_01.png` 至 `<id>_12.png`，放入 `outputs/3dgsqa/views/`，即可直接开始[训练与评测](#训练与评测)。

如需自行渲染，运行以下命令为每个样本生成 12 张视图。

```bash
python -m scripts.render_3dgsqa
```

## 训练与评测

依次运行以下命令，提取特征、训练 GSIP-QA 并评测测试集上的预测结果。

```bash
python -m scripts.prepare 3dgsqa --splits data/3dgsqa/splits.csv
python -m scripts.train 3dgsqa --splits data/3dgsqa/splits.csv
python -m scripts.evaluate outputs/3dgsqa/models/predictions.csv
```

[`prepare.py`](scripts/prepare.py) 默认一次提取 CLIP、GRG 和 N3-EMA 三路特征。

模型选择阶段用 `train` 训练 N3-EMA 编码器并计算标准化参数。[最终训练](gsipqa/training.py)时，按 CSV 中的行序合并 `train` 和 `val`，重新训练编码器并计算标准化参数。

[`evaluate.py`](scripts/evaluate.py) 用测试集的原始预测分数计算 PLCC、SRCC、KRCC 和 RMSE。

### 输出文件

`train` 默认按 `splits.csv` 逐折训练，分别保存模型和预测结果。下方列出了第 0 折的文件和所有折的汇总结果。

```text
outputs/3dgsqa/
├── views/<id>_01.png ... <id>_12.png
├── features/
│   ├── clip12_features.npy
│   ├── grg/
│   └── n3_ema/fold_0/final/encoder.pt
└── models/
    ├── fold_0/
    │   ├── checkpoint.pt
    │   ├── final_normalizers.npz
    │   └── predictions.csv
    ├── predictions.csv
    └── fold_metrics.csv
```

## 单样本评分

以 `object.ply` 为例，将 `object_01.png` 至 `object_12.png` 放入 `--views` 指定的目录。复测数据集中的样本时，请保留 PLY 原文件名，方便 `predict` 从 `encoder.pt` 中读取对应的采样序号。

```bash
python -m scripts.predict /path/to/object.ply --views /path/to/views \
  --model outputs/3dgsqa/models/fold_0 \
  --encoder outputs/3dgsqa/features/n3_ema/fold_0/final/encoder.pt
```

## 引用

如果本项目对您的研究有所帮助，请引用我们的论文：

```bibtex
@inproceedings{sun2027gsipqa,
  title     = {GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment},
  author    = {Sun, Ruijie and Xiong, Jian and Chen, Mingkai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 联系方式

如有问题，请提交 GitHub Issue 或发送邮件至 [a15834013909@gmail.com](mailto:a15834013909@gmail.com)。
