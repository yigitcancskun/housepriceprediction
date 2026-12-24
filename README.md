# House Price Prediction

<p align="left">
  <a href="https://github.com/yigitcancskun/housepriceprediction"><img src="https://img.shields.io/badge/GitHub-yigitcancskun%2Fhousepriceprediction-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub" /></a>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Optuna-2F6DB5?style=flat-square" alt="Optuna" />
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle" />
</p>

<p align="center"><img src="assets/readme/ana.gif" width="840" alt="A quiet street in daylight. The data row for House 1461 moves along a bench: it is cleaned, gains new features and passes 3 models side by side. It comes back to the house as a price tag that says &quot;$ ?&quot;."></p>

Predicting house sale prices in Ames, Iowa with a blend of Kernel Ridge, Ridge and XGBoost, tuned with Optuna. Built for Kaggle's [Housing Prices Competition for Kaggle Learn Users](https://www.kaggle.com/competitions/home-data-for-ml-course).

**Result: 59th place on the public leaderboard with a score of 13,044** (mean absolute error in US dollars, November 2025).

<img width="1336" height="199" alt="Kaggle leaderboard entry: rank 59, score 13044.22752" src="https://github.com/user-attachments/assets/34ce7643-9a0f-45f9-b7bb-9d26cb71b050" />

## One house, from row to price

One row goes in and one price comes out. The pictures on this page follow the first house in `test.csv`, Id 1461, one of the houses the notebook has to price.

### 1. The blanks get a meaning

<p align="center"><img src="assets/readme/temizlik.gif" width="840" alt="Four cards from the row are cleaned. Alley goes from NA to None. PoolQC and FireplaceQu go from NA to None and then to 0. Fence goes from MnPrv to 3."></p>

The row for house 1461 says `NA` under `Alley`, `PoolQC` and `FireplaceQu`. Here that means the house has no alley access, pool or fireplace, so the notebook writes `None` and, for the two quality ratings, turns it into 0. The fence type, `MnPrv`, becomes 3, its place in an ordered list of fence types.

### 2. New columns from old ones

<p align="center"><img src="assets/readme/ozellikler.gif" width="840" alt="Floor blocks are stacked into TotalSF, with an empty outline where a second floor would be. One bathroom goes into TotalBath and two calendar pages give HouseAge. Flags read HasGarage 1, HasBsmt 1, Has2ndFlr 0, HasFireplace 0, HasPool 0."></p>

The transformer then adds up the floor areas and bathrooms, works out how old the house was when it was sold, and notes whether it has things like a garage or a second floor. Numbers are scaled and the remaining text columns are split into yes-or-no columns before any model sees them.

### 3. Three models read the same house

<p align="center"><img src="assets/readme/modeller.gif" width="840" alt="Three machines, Kernel Ridge, Ridge and XGBoost, stand side by side in front of rows of small houses with the words &quot;learned from 1,446 houses&quot;. Each takes a copy of the same row and prints its own guess of the log price; no number is shown."></p>

Kernel Ridge, Ridge and XGBoost each make their own guess. All three learned from the 1,446 training houses left after outlier removal, and they guess the logarithm of the price, not the price itself.

### 4. Three guesses become one price

<p align="center"><img src="assets/readme/fiyat.gif" width="840" alt="Three guesses are poured into one container, the weighted blend. It runs through a machine labelled expm1 and a price tag that says &quot;$ ?&quot; is hung on the house."></p>

The guesses are mixed with weights of 0.40, 0.40 and 0.10 and turned back into dollars. Those weights add up to 0.90, so the mix has to be divided by 0.90 first; the notebook does not do this yet, as the note on the blend weights below explains. The price tag keeps its question mark because the notebook does not store a prediction for this house.

## How it works

```mermaid
flowchart LR
    A[Raw data<br/>79 features] --> B[HouseFeatureTransformer<br/>clean, engineer, encode]
    B --> C[StandardScaler +<br/>OneHotEncoder]
    C --> D[Kernel Ridge]
    C --> E[Ridge]
    C --> F[XGBoost]
    D --> G[Weighted blend]
    E --> G
    F --> G
    G --> H[Sale price]
```

1. **Outlier removal.** 14 of the 1,460 training rows are dropped: prices above the 99.5th percentile, living area above 4,000 sq ft and lots above 100,000 sq ft.
2. **Log target.** Models are trained on `log1p(SalePrice)`, and predictions are converted back with `expm1`.
3. **Feature engineering.** A custom scikit-learn transformer does all the cleaning and feature work (details below).
4. **Tuning.** Optuna runs 50 trials per model, scored by RMSE on the log price with 5-fold cross-validation.
5. **Blending.** The three predictions are combined as a weighted sum on the log scale.

### Feature engineering

`HouseFeatureTransformer` sits inside each model's pipeline, so the neighborhood medians it learns come only from the training folds during cross-validation.

| Step | What it does |
|---|---|
| Missing values | `None` or 0 where the house lacks the feature (no garage, no basement); neighborhood median for `LotFrontage`; most frequent value for the remaining categories |
| New features | `TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, and flags for pool, second floor, garage, basement and fireplace |
| Ordinal encoding | Quality ratings such as `Po` to `Ex` become ordered numbers |
| Skewed features | `log1p` on 15 columns, including `LotArea`, `GrLivArea` and `TotalSF` |
| Cleanup | Drops the source columns that the new features replace |

## Cross-validation results

5-fold out-of-fold scores on the 1,446 remaining training rows:

| Model | RMSE (log price) | MAE (USD) |
|---|---:|---:|
| Kernel Ridge | 0.1103 | 12,699 |
| Ridge | 0.1104 | 13,026 |
| XGBoost | 0.1151 | 13,405 |
| **Blend** | **0.1089** | **12,612** |

The blend beats every single model. These scores come from a rerun with a fixed Optuna seed. Hyperparameters were tuned on the same folds, so the scores are slightly optimistic. The notebook does not fix the seed, so your numbers may differ a little.

> **Note on the blend weights:** the notebook uses 0.40 Kernel Ridge, 0.40 Ridge and 0.10 XGBoost, which add up to 0.90. On the log scale this makes the predicted prices far too low. Divide the blended value by 0.90 before `expm1`, as was done for the table above.

## Run it

```bash
git clone https://github.com/yigitcancskun/housepriceprediction.git
cd housepriceprediction
pip install pandas seaborn matplotlib scikit-learn xgboost optuna jupyter
jupyter notebook eda-housing-prices-competition.ipynb
```

Run all cells. Tuning takes a few minutes, and the predictions are saved to `submission_stacked.csv`.

## Files

| File | Contents |
|---|---|
| `eda-housing-prices-competition.ipynb` | Data exploration, feature engineering, tuning and blending |
| `train.csv` | 1,460 houses with sale prices |
| `test.csv` | 1,459 houses to predict |

## Credits

The exploratory data analysis is based on [EDA_Housing_Prices_Competition](https://www.kaggle.com/code/computervisi/eda-housing-prices-competition/notebook) by computervisi on Kaggle. The data comes from the [Kaggle competition](https://www.kaggle.com/competitions/home-data-for-ml-course/data).
