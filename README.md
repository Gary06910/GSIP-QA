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

**December 1, 2026** · Our paper was accepted to AAAI 2027.

## Code

We will release the GSIP-QA source code here before the paper is published.

## Overview

GSIP-QA estimates the perceptual quality of a 3D Gaussian Splatting (3DGS) reconstruction without a pristine reference. It combines features from rendered views and individual Gaussians with **Gaussian Relational Geometry (GRG)**, which describes how neighboring Gaussians are arranged.

![GSIP-QA framework](./assets/gsip-qa-framework.png)

GRG traces short paths between Gaussian centers. The path `i → j → k` is a chain. Adding the edge `k → i` gives a closure. Along each path, we measure log edge lengths, unsigned angles between local normals, and direction drift.

We select and summarize representative paths separately for chains and closures. The structured readout processes the two summaries both individually and together.

On both 3DGS-QA and MUGSQA, GSIP-QA achieved the highest PLCC, SRCC, and KRCC and the lowest RMSE among the methods we compared.

## Citation

```bibtex
@inproceedings{sun2027gsipqa,
  title     = {GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment},
  author    = {Sun, Ruijie and Xiong, Jian and Chen, Mingkai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

[Open an issue](https://github.com/Gary06910/GSIP-QA/issues) or email [a15834013909@gmail.com](mailto:a15834013909@gmail.com).
