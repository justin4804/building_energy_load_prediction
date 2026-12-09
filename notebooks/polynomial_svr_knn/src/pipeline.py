"""End-to-end experiment driver (used by main.py and by the notebook)."""
from __future__ import annotations

import pandas as pd

from .config import MODELS_DIR, TABLES_DIR, TARGETS
from .data_utils import load_raw_data, split_data, split_index_table
from .train import run_target, save_models, save_tables
from .visualize import make_all_figures


def run_all(verbose: bool = True):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data()
    X_train, X_test, y_train, y_test = split_data(df)
    if verbose:
        print(f"Data: {df.shape} | train={len(X_train)} test={len(X_test)} | features={list(X_train.columns)}")

    summaries, cvs, preds, best = [], [], [], {}
    for target in TARGETS:  # heating and cooling: fully separate searches/models
        s, c, p, fitted = run_target(target, X_train, y_train[target], X_test, y_test[target], verbose)
        best[target] = save_models(target, fitted, s)
        summaries.append(s)
        cvs.append(c)
        preds.append(p)

    summary = pd.concat(summaries, ignore_index=True)
    save_tables(summary, pd.concat(cvs, ignore_index=True), pd.concat(preds, ignore_index=True),
                split_index_table(X_train, X_test))
    figures = make_all_figures()
    if verbose:
        print("Best models (selected by CV RMSE):", best)
        print(f"Saved {len(figures)} figures.")
    return summary, best
