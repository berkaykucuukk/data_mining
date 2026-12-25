# Rain in Australia: will it rain tomorrow?

Data Mining (FEE308) course project by Saffet Gökay Kadık and Berkay Küçük.

We predict `RainTomorrow` (Yes/No) from today's weather observations. Rainfall is recorded for the 24 hours to 9am, so `RainTomorrow` means more than 1 mm of rain between 9am today and 9am tomorrow.

## Data

[Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) (Kaggle): 145,460 daily observations from 49 stations, 2007–2017.
The file is included as `data/weatherAUS.csv`. To download it again, get `weatherAUS.csv` from the Kaggle page and put it in `data/`.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

## Notebooks (run in order)

| Notebook | Content |
|---|---|
| `BerkayKucuk_23040102022_RainInAustralia_FEE308_1_eda.ipynb` | Exploratory data analysis |
| `SaffetGokayKadik_23040102023_RainInAustralia_FEE308_2_feature_engineering.ipynb` | Cleaning, new features, preprocessing pipeline |
| `BerkayKucuk_23040102022_RainInAustralia_FEE308_3_feature_selection.ipynb` | Filter, wrapper and embedded methods |
| `SaffetGokayKadik_23040102023_RainInAustralia_FEE308_4_modeling.ipynb` | Single models and ensembles (training set only) |
| `BerkayKucuk_23040102022-SaffetGokayKadik_23040102023_RainInAustralia_FEE308_5_tuning_and_error_analysis.ipynb` | Hyperparameters, threshold, final test evaluation, error analysis, measurement times |
| `SaffetGokayKadik_23040102023_RainInAustralia_FEE308_6_l1_path.ipynb` | Individual path: L1 selection (Saffet Gökay Kadık) |
| `BerkayKucuk_23040102022_RainInAustralia_FEE308_7_mutual_information_path.ipynb` | Individual path: mutual information (Berkay Küçük) |

Shared preprocessing is in `src/preprocessing.py`. The shared folds, metrics and comparison table are in `src/evaluation.py`. Figures are saved to `results/`.

Dataset licence and citation: CC0 Public Domain.
[1] J. Young, "Rain in Australia," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

## Method

- Chronological train/test split (about 80/20) at a date boundary
- 5-fold `TimeSeriesSplit` on the training set
- Imputation, scaling and encoding fitted inside a scikit-learn `Pipeline`

## Test results (tuned HistGradientBoosting, threshold 0.57 chosen on training data)

| ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| 0.887 | 0.741 | 0.665 | 0.620 | 0.719 |

A model that always predicts "No" has PR-AUC 0.223 and F1 0.

## Important limitation

The 3pm and full-day measurements overlap with the period of `RainTomorrow`. In cross-validation, PR-AUC of the tuned model falls from 0.742 to 0.602 when only measurements known by 9am are used. The results are therefore not the accuracy of a morning forecast. See section 6 of notebook 5.
