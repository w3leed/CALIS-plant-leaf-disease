# CALIS: Confusion-Aware, Background-Invariant Supervision for Reliable and Explainable Plant Leaf Disease Recognition

This repository contains the complete pipeline, configurations, fixed split files, result
artifacts, and auditing scripts for the paper *CALIS: Confusion-Aware, Background-Invariant
Supervision for Reliable and Explainable Plant Leaf Disease Recognition* (Scientific Reports).

CALIS is a training objective that converts explainable-AI diagnostics into explicit constraints:
an attention–background penalty, a background-invariance consistency term, and a confusion-aware
margin. The main result is a large, statistically significant, and transferable reduction in the
Background Sensitivity Index (BSI) while clean-set accuracy is maintained.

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
```

The notebooks in `notebooks/` reproduce the full study (baselines, CALIS, ablation, cross-dataset,
explanation audits, robustness, mobile export, seeds, and margin sensitivity).

## Key results (PlantVillage, 15 classes)

- BSI reduced from 0.680 to 0.081 (88.2% relative reduction; Wilcoxon p < 0.001).
- Clean-set accuracy maintained (0.963 → 0.969; McNemar p = 0.15, statistically equivalent).
- Background-invariance transfers zero-shot to PlantDoc, RoCoLe, and BRACOL.

## License

Released for academic use accompanying the paper.
