# CALIS: Confusion-Aware, Lesion-Focused, and Background-Invariant Supervision Guided by Explainable AI for Plant Leaf Disease Recognition

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20877510.svg)](https://doi.org/10.5281/zenodo.20877510)

This repository contains the complete pipeline, configurations, fixed split files, result
artifacts, and auditing scripts for the paper *CALIS: Confusion-Aware, Lesion-Focused, and Background-Invariant Supervision Guided by Explainable AI for Plant Leaf Disease Recognition* (Scientific Reports).

CALIS is a training objective that converts explainable-AI diagnostics into explicit constraints:
an attention–background penalty, a background-invariance consistency term, and a confusion-aware
margin. The main result is a statistically significant reduction in the Background Sensitivity
Index (BSI) that transfers zero-shot to three unseen datasets, while clean-set accuracy is
maintained.

Archived release (DOI, all versions): https://doi.org/10.5281/zenodo.20877510

Trained-model weights and raw evaluation outputs (`runs_v2`) are archived in Zenodo version v1.2:
https://doi.org/10.5281/zenodo.20979364

## Repository structure

```
.
├── code/        Modular, runnable pipeline (data, models, metrics, training, auditing)
├── notebooks/   The end-to-end Colab notebooks used to produce every result
├── results/     All result artifacts (metrics, confidence intervals, tables, predictions)
├── splits/      The fixed PlantVillage index split (seed 42)
└── figures/     Result charts (ablation, corruptions, cross-dataset, attributions)
```

## Environment

- Python 3.8+, TensorFlow 2.x (Keras API)
- NumPy, pandas, scikit-learn, SciPy, OpenCV, matplotlib, kagglehub

```bash
pip install tensorflow numpy pandas scikit-learn scipy opencv-python matplotlib kagglehub
```

## Reproducibility

All experiments use a fixed random seed (42) and a fixed stratified split of PlantVillage
(14,446 / 3,095 / 3,097), provided in `splits/split_seed42.json`. Each reported number is
reproducible from the released artifacts in `results/`.

## How to run

```bash
cd code
python train.py            # trains baselines + CALIS; writes metrics and predictions
python evaluate_xai.py     # explanation-faithfulness and confusion analysis
python cross_dataset.py    # zero-shot cross-dataset evaluation
python count_label_mapping.py   # healthy/diseased label counts per target dataset (no model needed)
```

The notebooks in `notebooks/` reproduce the full study (baselines, CALIS, ablation, cross-dataset,
explanation audits, robustness, mobile export, seeds, and margin sensitivity).

## Key results

- Zero-shot transfer (no fine-tuning): predicted-class BSI reduced by 33.0% on PlantDoc,
  34.4% on RoCoLe, and 59.7% on BRACOL (Wilcoxon p < 0.001 on each).
- PlantVillage (15 classes, consistency check under the training perturbation): BSI reduced
  from 0.680 to 0.081 (88.2%; Wilcoxon p < 0.001).
- Clean-set accuracy maintained (0.963 → 0.969; McNemar p = 0.15, difference not significant).

## Healthy/diseased labels on the target datasets

| Dataset | Total images | Matched healthy | Matched diseased | Fallback healthy |
|---|---|---|---|---|
| PlantDoc | 2,922 | 0 | 2,099 | 823 |
| RoCoLe | 1,560 | 791 | 769 | 0 |
| BRACOL | 2,885 | 0 | 0 | 2,885 |

Produced by `code/count_label_mapping.py`. BRACOL is distributed in detection format with no
class directories, so it is used only for the label-free BSI.

## License

Released under the Creative Commons Attribution 4.0 International license (CC BY 4.0), the same
license as the Zenodo deposit; see `LICENSE`. Please cite the paper and the Zenodo record when
you use this work (`CITATION.cff`).
