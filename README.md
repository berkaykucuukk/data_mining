# Rain in Australia: will it rain tomorrow?

Data Mining (FEE308) course project by Saffet Gökay Kadık and Berkay Küçük.

We predict `RainTomorrow` (Yes/No) from today's weather observations.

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
| `01_eda` | Exploratory data analysis |
| `02_feature_engineering` | Cleaning, new features, preprocessing pipeline |
| `03_feature_selection` | Filter, wrapper and embedded methods |
| `04_modeling` | Single models and ensembles (training set only) |
| `05_tuning_and_error_analysis` | Hyperparameters, threshold, final test evaluation, error analysis |

Shared preprocessing is in `src/preprocessing.py`. Figures are saved to `results/`.

Dataset licence and citation: CC0 Public Domain.
[1] J. Young, "Rain in Australia," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

## Method

- Chronological train/test split (about 80/20) at a date boundary
- 5-fold `TimeSeriesSplit` on the training set
- Imputation, scaling and encoding fitted inside a scikit-learn `Pipeline`

## Test results (tuned HistGradientBoosting, threshold 0.60 chosen on training data)

| ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| 0.887 | 0.739 | 0.666 | 0.633 | 0.702 |

A model that always predicts "No" has PR-AUC 0.223 and F1 0.
