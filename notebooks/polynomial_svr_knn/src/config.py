"""Central configuration shared by every script and the notebook."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "ENB2012_data.xlsx"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

# ---- Fixed protocol shared by the whole team -------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FEATURE_COLUMNS = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
TARGETS = {"heating": "Y1", "cooling": "Y2"}  # model family name -> column name
TARGET_LABELS = {"heating": "Heating Load (Y1)", "cooling": "Cooling Load (Y2)"}

# ---- Grid-search settings ---------------------------------------------------
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
REFIT_METRIC = "RMSE"  # metric used to choose hyper-parameters (CV only)
N_JOBS = -1

MODEL_ORDER = [
    "Poly2-Ridge",
    "Poly2-Lasso",
    "Poly3-Ridge",
    "Poly3-Lasso",
    "SVR-RBF",
    "KNN",
]
MODEL_COLORS = {
    "Poly2-Ridge": "#1f77b4",
    "Poly2-Lasso": "#6baed6",
    "Poly3-Ridge": "#d62728",
    "Poly3-Lasso": "#ff9896",
    "SVR-RBF": "#2ca02c",
    "KNN": "#ff7f0e",
}
