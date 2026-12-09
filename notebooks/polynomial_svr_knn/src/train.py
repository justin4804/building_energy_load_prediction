"""Run all grid searches for one target and collect every result."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold

from .config import (
    CV_FOLDS, FEATURE_COLUMNS, MODELS_DIR, N_JOBS, RANDOM_STATE, REFIT_METRIC,
    SCORING, TABLES_DIR, TARGETS, TEST_SIZE,
)
from .models import get_experiment_specs


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _tidy_cv_results(gs: GridSearchCV, target: str, model: str) -> pd.DataFrame:
    """Convert GridSearchCV.cv_results_ into a readable table (positive errors)."""
    raw = pd.DataFrame(gs.cv_results_)
    out = pd.DataFrame({"target": target, "model": model}, index=raw.index)
    out = pd.concat([out, raw.filter(like="param_")], axis=1)
    out["params"] = [json.dumps(p, default=str) for p in raw["params"]]
    for metric in SCORING:
        sign = 1.0 if metric == "R2" else -1.0
        for split in ("test", "train"):
            tag = "cv" if split == "test" else "train"
            out[f"{tag}_{metric}_mean"] = sign * raw[f"mean_{split}_{metric}"]
            out[f"{tag}_{metric}_std"] = raw[f"std_{split}_{metric}"]
    out["rank_by_cv_RMSE"] = raw[f"rank_test_{REFIT_METRIC}"]
    out["mean_fit_time_s"] = raw["mean_fit_time"]
    return out


def run_target(target: str, X_train, y_train, X_test, y_test, verbose=True):
    """Tune and evaluate every model for ONE target (completely independent)."""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    summary_rows, cv_frames, pred_frames, fitted = [], [], [], {}

    for spec in get_experiment_specs():
        t0 = time.time()
        gs = GridSearchCV(
            estimator=clone(spec.estimator),
            param_grid=spec.param_grid,
            scoring=SCORING,
            refit=REFIT_METRIC,
            cv=cv,
            n_jobs=N_JOBS,
            return_train_score=True,
            error_score="raise",
        )
        gs.fit(X_train, y_train)  # test set is NOT touched here
        elapsed = time.time() - t0

        cv_df = _tidy_cv_results(gs, target, spec.name)
        cv_frames.append(cv_df)
        best = cv_df.iloc[gs.best_index_]

        # Test metrics are computed once, AFTER tuning, for reporting only.
        best_est = gs.best_estimator_
        pred_test = best_est.predict(X_test)
        pred_train = best_est.predict(X_train)
        test_m = regression_metrics(y_test, pred_test)
        train_m = regression_metrics(y_train, pred_train)

        n_feat, n_nonzero = np.nan, np.nan
        if spec.family == "Polynomial":
            n_feat = int(best_est.named_steps["poly"].n_output_features_)
            n_nonzero = int(np.sum(best_est.named_steps["reg"].coef_ != 0))

        summary_rows.append({
            "target": target,
            "target_column": TARGETS[target],
            "model": spec.name,
            "family": spec.family,
            "degree": spec.degree,
            "regularizer": spec.regularizer,
            "best_params": json.dumps(gs.best_params_, default=str),
            "n_grid_points": len(cv_df),
            "cv_MAE_mean": best["cv_MAE_mean"], "cv_MAE_std": best["cv_MAE_std"],
            "cv_RMSE_mean": best["cv_RMSE_mean"], "cv_RMSE_std": best["cv_RMSE_std"],
            "cv_R2_mean": best["cv_R2_mean"], "cv_R2_std": best["cv_R2_std"],
            "train_MAE": train_m["MAE"], "train_RMSE": train_m["RMSE"], "train_R2": train_m["R2"],
            "test_MAE": test_m["MAE"], "test_RMSE": test_m["RMSE"], "test_R2": test_m["R2"],
            "n_expanded_features": n_feat,
            "n_nonzero_coefficients": n_nonzero,
            "tuning_time_s": elapsed,
        })
        pred_frames.append(pd.DataFrame({
            "target": target, "model": spec.name,
            "row_index": X_test.index.values,
            "y_true": np.asarray(y_test), "y_pred": pred_test,
            "residual": np.asarray(y_test) - pred_test,
        }))
        fitted[spec.name] = best_est
        if verbose:
            print(f"[{target:7s}] {spec.name:12s} CV-RMSE={best['cv_RMSE_mean']:.4f} "
                  f"(+/-{best['cv_RMSE_std']:.4f})  best={gs.best_params_}  ({elapsed:.1f}s)")

    return (pd.DataFrame(summary_rows), pd.concat(cv_frames, ignore_index=True),
            pd.concat(pred_frames, ignore_index=True), fitted)


def select_best_model(summary: pd.DataFrame) -> str:
    """Pick the model with the lowest CROSS-VALIDATION RMSE (never the test set)."""
    return summary.loc[summary["cv_RMSE_mean"].idxmin(), "model"]


def save_models(target: str, fitted: dict, summary: pd.DataFrame) -> str:
    """Save every tuned model and the CV-selected best model for this target."""
    all_dir = MODELS_DIR / "all_models"
    all_dir.mkdir(parents=True, exist_ok=True)
    for name, est in fitted.items():
        joblib.dump(est, all_dir / f"{target}_{name}.joblib")

    best_name = select_best_model(summary)
    joblib.dump(fitted[best_name], MODELS_DIR / f"best_{target}_model.joblib")
    row = summary[summary["model"] == best_name].iloc[0]
    meta = {
        "target": target,
        "target_column": TARGETS[target],
        "selected_model": best_name,
        "selection_rule": "lowest mean 5-fold CV RMSE on the training set",
        "best_params": json.loads(row["best_params"]),
        "cv_metrics": {m: float(row[f"cv_{m}_mean"]) for m in ("MAE", "RMSE", "R2")},
        "test_metrics_reporting_only": {m: float(row[f"test_{m}"]) for m in ("MAE", "RMSE", "R2")},
        "feature_columns": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(MODELS_DIR / f"best_{target}_model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return best_name


def save_tables(summary, cv_all, preds, split_idx) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ordered = summary.sort_values(["target", "cv_RMSE_mean"]).copy()
    ordered["rank_by_cv_RMSE"] = ordered.groupby("target")["cv_RMSE_mean"].rank(method="min").astype(int)

    cv_cols = ["target", "model", "family", "degree", "regularizer", "best_params",
               "cv_MAE_mean", "cv_MAE_std", "cv_RMSE_mean", "cv_RMSE_std", "cv_R2_mean", "cv_R2_std",
               "rank_by_cv_RMSE"]
    test_cols = ["target", "model", "train_MAE", "train_RMSE", "train_R2",
                 "test_MAE", "test_RMSE", "test_R2"]
    ordered.to_csv(TABLES_DIR / "model_comparison_full.csv", index=False)
    ordered[cv_cols].to_csv(TABLES_DIR / "best_cv_scores_and_hyperparameters.csv", index=False)
    ordered[test_cols].to_csv(TABLES_DIR / "train_test_metrics.csv", index=False)
    cv_all.to_csv(TABLES_DIR / "all_grid_search_results.csv", index=False)
    preds.to_csv(TABLES_DIR / "test_predictions.csv", index=False)
    split_idx.to_csv(TABLES_DIR / "train_test_split_indices.csv", index=False)

    poly = ordered[ordered["family"] == "Polynomial"][
        ["target", "model", "degree", "regularizer", "best_params", "n_expanded_features",
         "n_nonzero_coefficients", "cv_RMSE_mean", "cv_RMSE_std", "cv_MAE_mean", "cv_R2_mean",
         "train_RMSE", "test_MAE", "test_RMSE", "test_R2"]
    ].sort_values(["target", "regularizer", "degree"])
    poly.to_csv(TABLES_DIR / "polynomial_degree_comparison.csv", index=False)
