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
    <a href="https://arxiv.org/abs/2612.21627"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv-red"></a>
    <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/Language-English-blue"></a>
    <a href="./README_zh.md"><img alt="中文" src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87-red"></a>
  </p>
</div>

## 📢 News

- **[2026-12-15]** Our paper is now available on [arXiv](https://arxiv.org/abs/2612.21627).
- **[2026-12-12]** We released the source code for GSIP-QA.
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

GSIP-QA fuses rendered-view, native Gaussian, and GRG representations for perceptual quality prediction. Experiments on 3DGS-QA show that GSIP-QA achieves state-of-the-art performance across all reported metrics.

## 💻 Code

[Setup](#setup) · [Data](#data) · [Training and evaluation](#training-and-evaluation) · [Scoring a sample](#scoring-a-sample) · [Citation](#citation)

GSIP-QA predicts a quality score from a Gaussian PLY file and 12 rendered views. The [regressor](gsipqa/model.py) combines three representations.

| Input | Representation per sample | Implementation |
|---|---|---|
| Ordered RGB views | 12 × 768 CLIP embeddings | [views.py](gsipqa/views.py) |
| Attributes of N Gaussians | `log(1 + N)` and 128 pooled N3-EMA features (129 values in total) | [native.py](gsipqa/native.py) |
| Local chains and closures | 16 Gaussian Relational Geometry (GRG) statistics | [grg.py](gsipqa/grg.py) |

## Setup

Use Python 3.10–3.12 and install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

### Renderer setup

To render views from PLY files, install the two [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) CUDA extensions in the same environment.

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./gaussian-splatting/submodules/simple-knn
```

## Data

Download [3DGS-QA](https://huggingface.co/datasets/dyn2024/3DGS-QA) and place the PLY files in `data/3dgsqa/raw/`.

```text
data/3dgsqa/
├── metadata.xlsx
├── splits.csv
└── raw/<id>.ply
```

Save the original MOS table as `metadata.xlsx`.

| Column | Value |
|---|---|
| `3DGS_name` | PLY filename without the extension, matching `<id>` |
| `Content` | Identifier shared by reconstructions of the same object or scene |
| `MOS` | Numeric mean opinion score |

Use the same `splits.csv` for `prepare` and `train`. The header is `fold,sample_id,split`, where `sample_id` matches `3DGS_name`. Each fold contains `train`, `val` and `test` sets.

### Rendering

If you already have the 12 views, put them in `outputs/3dgsqa/views/` and skip to [training](#training-and-evaluation). Name them `<id>_01.png` through `<id>_12.png` in camera order.

To render 12 views per sample, run the following command.

```bash
python -m scripts.render_3dgsqa
```

## Training and evaluation

Run the following commands to extract features, train GSIP-QA and evaluate the test predictions.

```bash
python -m scripts.prepare 3dgsqa --splits data/3dgsqa/splits.csv
python -m scripts.train 3dgsqa --splits data/3dgsqa/splits.csv
python -m scripts.evaluate outputs/3dgsqa/models/predictions.csv
```

[`prepare.py`](scripts/prepare.py) extracts CLIP, GRG and N3-EMA features in one run.

For model selection, we fit the N3-EMA encoder and normalization statistics on `train`. For [final training](gsipqa/training.py), we refit both on `train` and `val` in CSV order.

[`evaluate.py`](scripts/evaluate.py) computes PLCC, SRCC, KRCC and RMSE from the raw test predictions.

### Outputs

`train` saves a checkpoint and predictions for each fold in `splits.csv`. The layout below shows fold 0 and the combined results.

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

## Scoring a sample

For `object.ply`, put `object_01.png` through `object_12.png` in the `--views` directory. When rescoring a dataset sample, keep the original PLY filename so `predict` can look up its sampling index in `encoder.pt`.

```bash
python -m scripts.predict /path/to/object.ply --views /path/to/views \
  --model outputs/3dgsqa/models/fold_0 \
  --encoder outputs/3dgsqa/features/n3_ema/fold_0/final/encoder.pt
```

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
