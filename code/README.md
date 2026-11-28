# CALIS — Source Code

This repository contains the full pipeline used in the paper: dataset preparation, baseline and
CALIS training, quantitative reliability auditing (Background Sensitivity Index, statistical
testing), explanation-faithfulness analysis, cross-dataset evaluation, and mobile export.

## Environment

- Python 3.8+
- TensorFlow 2.x (Keras API)
- NumPy, pandas, scikit-learn, SciPy, OpenCV, matplotlib
- kagglehub (for dataset download)

Install:

```bash
pip install tensorflow numpy pandas scikit-learn scipy opencv-python matplotlib kagglehub
```

## Reproducibility

All experiments use a fixed random seed (42) and a fixed stratified split of PlantVillage
(14,446 / 3,095 / 3,097). The split index file is written on first run and reused thereafter, so
every result can be reproduced exactly.

## Files

| File | Purpose |
|------|---------|
| `config.py` | Fixed experimental configuration (paths, hyperparameters, loss weights). |
| `data_pipeline.py` | Dataset indexing, stratified split, leaf-mask and background-perturbation, input pipeline. |
| `models.py` | Transfer-learning backbones and the CALIS training objective. |
| `metrics.py` | Evaluation, Background Sensitivity Index, bootstrap confidence intervals, significance tests. |
| `train.py` | Train the baselines and CALIS; write metrics and per-sample predictions. |
| `cross_dataset.py` | Zero-shot binary (healthy/diseased) evaluation and BSI on external datasets. |
| `count_label_mapping.py` | Counts matched/fallback healthy and diseased labels per target dataset (no TensorFlow needed). |
| `evaluate_xai.py` | Grad-CAM leaf-focus and faithfulness metrics; confusion-reduction analysis. |

## Typical run order

```bash
python train.py            # trains baselines + CALIS, writes metrics and predictions
python evaluate_xai.py     # explanation-faithfulness and confusion analysis
python cross_dataset.py    # external-dataset generalization (zero-shot)
```

Outputs are written under the directory given by `OUT_DIR` in `config.py`.
