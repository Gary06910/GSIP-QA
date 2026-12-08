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
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/Language-English-blue"></a>
    <a href="./README_zh.md"><img alt="中文" src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-red"></a>
  </p>
</div>

## 📢 动态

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

GSIP-QA 融合渲染视图、原生高斯和 GRG 表征进行感知质量预测。在 3DGS-QA 和 MUGSQA 上的实验表明，GSIP-QA 在全部报告指标上均达到当前最佳性能。

## 💻 代码与模型

**即将发布。** 代码和预训练模型将在论文正式出版前公开。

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
