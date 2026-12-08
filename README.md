<div align="center">
  <h1>GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment</h1>
  <p><strong><em>AAAI 2027 Main Technical Track</em></strong></p>
  <p>
    Ruijie Sun<sup>1</sup>,
    Jian Xiong<sup>1,†</sup>,
    Mingkai Chen<sup>1</sup>
  </p>
  <p>
    <sup>1</sup> Nanjing University of Posts and Telecommunications
    <br>
    <sup>†</sup> Corresponding author: Jian Xiong
  </p>
  <p>
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/Language-English-blue"></a>
    <a href="./README_zh.md"><img alt="中文" src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-red"></a>
  </p>
</div>

## 📢 News

- **[2026-12-01]** Our paper was accepted by **AAAI 2027**.

## 📜 Introduction

GSIP-QA is a no-reference 3D Gaussian Splatting quality assessment method that explicitly models local relational geometry among neighboring Gaussian primitives. It introduces **Gaussian Relational Geometry (GRG)** to organize local relation instances as chain and closure relations, then fuses the GRG, rendered-view, and native Gaussian representations for perceptual quality prediction.

The overall framework of GSIP-QA is shown below.

<p align="center">
  <img src="./assets/gsip-qa-framework.png" alt="Overall framework of GSIP-QA" width="100%">
</p>
<p align="center"><em>Overall framework of GSIP-QA.</em></p>

## 🌟 Major Contributions

### 1. 📐 Gaussian Relational Geometry

We introduce **GRG** as an explicit source of structural information complementary to rendered-view appearance and native Gaussian attributes. GRG organizes local relations among neighboring Gaussian primitives as chain and closure relations.

### 2. 🧱 Structure-Aware Relation Modeling

GRG uses log edge length, unsigned normal angle, and direction drift to characterize spatial separation, relative orientation, and directional evolution. Representative relation selection, type-wise aggregation, and structured readout produce a compact sample-level GRG representation.

### 3. 📊 GSIP-QA Quality Prediction

GSIP-QA fuses rendered-view, native Gaussian, and GRG representations for perceptual quality prediction. Experiments on 3DGS-QA and MUGSQA show that GSIP-QA achieves state-of-the-art performance across all reported metrics.

## 💻 Code and Models

**Coming Soon!** The code and pretrained models will be released before the official publication of the paper.

## Citation

If you find this project helpful for your research, please cite our paper:

```bibtex
@inproceedings{sun2027gsipqa,
  title     = {GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment},
  author    = {Sun, Ruijie and Xiong, Jian and Chen, Mingkai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

If you have any questions, please open a GitHub issue or contact us at [a15834013909@gmail.com](mailto:a15834013909@gmail.com).
