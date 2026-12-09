# Building Energy Load Prediction

**AIT511 Machine Learning - Course Project II (Problem 4.5)**
Predicting the **Heating Load (Y1)** and **Cooling Load (Y2)** of simulated residential buildings from eight design parameters, using the UCI Energy Efficiency dataset.
The repository contains each team member's training notebooks, the consolidated model comparison, and a working Streamlit application.

> Educational project. The data are simulated buildings (12 base shapes); predictions are not engineering calculations or energy certifications.

## Problem and dataset
- **Task:** regression, two continuous targets, modelled separately with the same eight inputs (the target of one model is never a feature of the other).
- **Data:** UCI Energy Efficiency (id 242), 768 rows, 8 features (`X1`-`X8`), targets `Y1` (heating) and `Y2` (cooling), no missing values.
  Source: <https://archive.ics.uci.edu/dataset/242/energy+efficiency>. The dataset is **not stored in this repository**; see [`data/README.md`](data/README.md) for how to obtain it.
- **Reference:** A. Tsanas and A. Xifara (2012), *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools*, Energy and Buildings 49, 560-567.

## Shared experimental protocol
| Rule | Setting |
|---|---|
| Split | `train_test_split(test_size=0.2, random_state=42)` -> 614 train / 154 test |
| Validation | 5-fold `KFold(shuffle=True, random_state=42)` on the training set only |
| Metrics | MAE, RMSE, R2 for every model; RMSE is the selection metric |
| Test set | used once for reporting, never for tuning or model selection |
| Leakage | preprocessing fitted on training data only (inside pipelines); no target used as a feature |

## Repository structure
```
building-energy-load-prediction/
├── README.md
├── data/                       how to obtain the dataset (no data files committed)
├── notebooks/
│   ├── member1_linear_regularized/
│   ├── member2_polynomial_svr_knn/
│   ├── member3_trees_bagging/
│   └── member4_gradient_boosting/
├── artifacts/                  result tables, figures and saved models per member
├── app/                        Streamlit application (self-contained)
```

## Results summary
Best model of each family by 5-fold CV RMSE on the training set (test scores reported once). Full table: `app/results/team_results.csv`.

| Family | Heating CV RMSE | Heating test RMSE | Cooling CV RMSE | Cooling test RMSE |
|---|---|---|---|---|
| Gradient boosting | **0.370** | 0.408 | **0.841** | 0.858 |
| Polynomial / SVR / KNN | 0.479 (Poly3-Ridge) | 0.542 | 1.561 (SVR-RBF) | 1.451 |
| Trees / Bagging / Random Forest | 0.485 (Decision Tree) | 0.485 | 1.591 (Random Forest) | 1.587 |
| Linear / regularised | 2.916 (OLS) | 3.025 | 3.223 (OLS) | 3.145 |

Key findings:
- Boosted trees are clearly the most accurate on the standard split; linear models are far behind because the load depends non-linearly on the design.
- Heating is predicted almost perfectly by several models (R2 about 0.997-0.999); the heating models are close to each other relative to the CV spread.
- Envelope geometry (relative compactness, surface/wall/roof area) is the main driver of both loads; glazing area and building height follow; orientation matters little for heating.
- Tree-based models do not extrapolate: when whole building shapes are held out, errors are several times larger (see the report).

## Streamlit application
```bash
cd app
python -m venv venv && source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt                       # use the scikit-learn version that trained the models
streamlit run app.py                                  # opens http://localhost:8501
```
The app predicts both loads from a selected building shape, orientation and glazing, and shows the model comparison, residual plots, feature importance and limitations.
It currently uses **HistGradientBoosting** for heating and **GradientBoosting** for cooling. To swap a model, edit `MODEL_CONFIG` at the top of `app/app.py` (details in `app/README.md`).

## Reproducing the notebooks
1. Download `ENB2012_data.xlsx` as described in [`data/README.md`](data/README.md).
2. Open the notebook of the member you want to reproduce (Google Colab or Jupyter) and run all cells; most notebooks read the Excel file from the working directory.
3. `member2_polynomial_svr_knn` is a standalone project: place the Excel file in its `data/` folder and run `python main.py`.

Python 3.10+ and scikit-learn are required; each notebook/folder lists any extra packages. Fixed random seed 42 is used throughout.

## Limitations
- Simulated data, 12 base shapes, 768 rows: results describe this building family, not measured real buildings.
- Strong collinearity among geometry features (`Surface_Area = Wall_Area + 2 x Roof_Area`) makes single-feature importance rankings model-dependent.
- Permutation importance for nearly unregularised polynomial models is inflated by extrapolation on shuffled inputs and should not be compared across model types.
- Importance indicates what a model uses, not a causal effect.
