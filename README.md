# GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment

🏆 Accepted to the Association for the Advancement of Artificial Intelligence Conference (AAAI), 2027!

## 🧩 Major Contributions

We introduce **GSIP-QA**, a no-reference 3D Gaussian Splatting quality assessment method that explicitly models local relational geometry among neighboring Gaussian primitives.

### 1. 🧭 Gaussian Relational Geometry

We introduce **Gaussian Relational Geometry (GRG)** as an explicit source of structural information complementary to rendered-view appearance and native Gaussian attributes. GRG organizes local relations among neighboring Gaussian primitives as chain and closure relations.

### 2. 🕸️ Structure-Aware Relation Modeling

GRG uses log edge length, unsigned normal angle, and direction drift to characterize spatial separation, relative orientation, and directional evolution. Representative relation selection, type-wise aggregation, and structured readout produce a compact sample-level GRG representation.

### 3. 🎯 GSIP-QA Quality Prediction

GSIP-QA fuses rendered-view, native Gaussian, and GRG representations for perceptual quality prediction. Experiments on 3DGS-QA and MUGSQA show that GSIP-QA achieves state-of-the-art performance across all reported metrics.

## 🛠️ Code and Models

The code and pretrained models are currently under preparation. The release will include:

- Training and evaluation code for GSIP-QA.
- Model checkpoints and configuration files.

**Stay tuned!** The complete release will be available before the official publication of the paper.

## 📚 Citation

If you find this project helpful for your research, please cite our paper:

```bibtex
@inproceedings{sun2027gsipqa,
  title     = {GSIP-QA: Gaussian Structural Information Perception for No-Reference 3D Gaussian Splatting Quality Assessment},
  author    = {Sun, Ruijie and Xiong, Jian and Chen, Mingkai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 📬 Contact

If you have any questions, please open a GitHub issue or contact us at [a15834013909@gmail.com](mailto:a15834013909@gmail.com).
