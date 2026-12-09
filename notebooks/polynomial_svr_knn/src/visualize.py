"""All figures. They are rebuilt purely from the CSV files written by train.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # file output; the notebook still displays saved PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR, MODEL_COLORS, MODEL_ORDER, TABLES_DIR, TARGET_LABELS

DPI = 150
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _load():
    summary = pd.read_csv(TABLES_DIR / "model_comparison_full.csv")
    preds = pd.read_csv(TABLES_DIR / "test_predictions.csv")
    cv_all = pd.read_csv(TABLES_DIR / "all_grid_search_results.csv")
    return summary, preds, cv_all


def plot_model_comparison(summary, target: str):
    """CV (mean +/- std) vs held-out test for MAE, RMSE and R2."""
    df = summary[summary["target"] == target].set_index("model").loc[MODEL_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(df))
    w = 0.38
    for ax, metric in zip(axes, ("MAE", "RMSE", "R2")):
        cv_vals, cv_err = df[f"cv_{metric}_mean"], df[f"cv_{metric}_std"]
        te_vals = df[f"test_{metric}"]
        ax.bar(x - w / 2, cv_vals, w, yerr=cv_err, capsize=3, color="#4c78a8", label="5-fold CV (train)")
        ax.bar(x + w / 2, te_vals, w, color="#f58518", label="Held-out test")
        ax.set_xticks(x)
        ax.set_xticklabels(df.index, rotation=30, ha="right")
        ax.set_title(metric + (" (higher is better)" if metric == "R2" else " (lower is better)"))
        if metric == "R2":
            lo = min(cv_vals.min(), te_vals.min())
            ax.set_ylim(max(0.0, lo - 0.02), 1.0)
            ax.set_title("R2 (higher is better, y-axis truncated)")
        for xi, v in zip(x + w / 2, te_vals):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08), frameon=False)
    fig.suptitle(f"Model comparison - {TARGET_LABELS[target]}", fontsize=13, y=1.02)
    return _save(fig, f"{target}_model_comparison.png")


def plot_actual_vs_predicted(summary, preds, target: str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    d = preds[preds["target"] == target]
    lo, hi = d[["y_true", "y_pred"]].min().min(), d[["y_true", "y_pred"]].max().max()
    pad = 0.03 * (hi - lo)
    for ax, model in zip(axes.ravel(), MODEL_ORDER):
        m = d[d["model"] == model]
        row = summary[(summary["target"] == target) & (summary["model"] == model)].iloc[0]
        ax.scatter(m["y_true"], m["y_pred"], s=22, alpha=0.7, color=MODEL_COLORS[model], edgecolor="k", linewidth=0.3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="Perfect prediction")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{model}\nTest R2={row.test_R2:.4f}  RMSE={row.test_RMSE:.3f}  MAE={row.test_MAE:.3f}", fontsize=10)
    fig.suptitle(f"Actual vs predicted (test set) - {TARGET_LABELS[target]}", fontsize=13)
    fig.tight_layout()
    return _save(fig, f"{target}_actual_vs_predicted.png")


def plot_residuals(preds, target: str):
    d = preds[preds["target"] == target]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharey=True)
    lim = np.abs(d["residual"]).max() * 1.1
    for ax, model in zip(axes.ravel(), MODEL_ORDER):
        m = d[d["model"] == model]
        ax.scatter(m["y_pred"], m["residual"], s=22, alpha=0.7, color=MODEL_COLORS[model], edgecolor="k", linewidth=0.3)
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual (actual - predicted)")
        ax.set_title(f"{model}  (mean={m['residual'].mean():+.3f}, sd={m['residual'].std():.3f})", fontsize=10)
    fig.suptitle(f"Residuals vs predicted (test set) - {TARGET_LABELS[target]}", fontsize=13)
    fig.tight_layout()
    return _save(fig, f"{target}_residuals.png")


def plot_residual_distribution(preds, target: str):
    d = preds[preds["target"] == target]
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [d[d["model"] == m]["residual"].values for m in MODEL_ORDER]
    bp = ax.boxplot(data, tick_labels=MODEL_ORDER, patch_artist=True, showfliers=True)
    for patch, m in zip(bp["boxes"], MODEL_ORDER):
        patch.set_facecolor(MODEL_COLORS[m])
        patch.set_alpha(0.7)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"Residual distribution (test set) - {TARGET_LABELS[target]}")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    return _save(fig, f"{target}_residual_distribution.png")


def plot_polynomial_degree_comparison(summary):
    """Degree 2 vs degree 3 for Ridge and Lasso, for both targets."""
    poly = summary[summary["family"] == "Polynomial"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    cols = [("cv_RMSE_mean", "CV RMSE (lower is better)", "cv_RMSE_std"),
            ("test_RMSE", "Test RMSE (lower is better)", None),
            ("test_R2", "Test R2 (higher is better)", None)]
    colors = {2: "#1f77b4", 3: "#d62728"}
    w = 0.36
    for r, target in enumerate(("heating", "cooling")):
        t = poly[poly["target"] == target]
        for c, (col, title, err) in enumerate(cols):
            ax = axes[r, c]
            for j, reg in enumerate(("Ridge", "Lasso")):
                for k, deg in enumerate((2, 3)):
                    row = t[(t["regularizer"] == reg) & (t["degree"] == deg)].iloc[0]
                    ax.bar(j + (k - 0.5) * w, row[col], w, color=colors[deg],
                           yerr=row[err] if err else None, capsize=3,
                           label=f"Degree {deg}" if j == 0 else None)
                    top = row[col] + (row[err] if err else 0.0)
                    ax.text(j + (k - 0.5) * w, top, f"{row[col]:.3f}", ha="center", va="bottom", fontsize=8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Ridge", "Lasso"])
            ax.set_title(f"{TARGET_LABELS[target]}\n{title}", fontsize=10)
            ax.grid(axis="x", visible=False)
            if col == "test_R2":
                lo = t[col].min()
                ax.set_ylim(max(0, lo - 0.01), 1.0005)
                ax.set_title(f"{TARGET_LABELS[target]}\nTest R2 (higher is better, y-axis truncated)", fontsize=10)
            else:
                ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Polynomial degree comparison (degree 2 vs degree 3)", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return _save(fig, "polynomial_degree_comparison.png")


def plot_alpha_curves(cv_all):
    """CV RMSE as a function of alpha for each degree (mean +/- std over 5 folds)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for r, target in enumerate(("heating", "cooling")):
        for c, reg in enumerate(("Ridge", "Lasso")):
            ax = axes[r, c]
            for deg, color in ((2, "#1f77b4"), (3, "#d62728")):
                name = f"Poly{deg}-{reg}"
                d = cv_all[(cv_all["target"] == target) & (cv_all["model"] == name)].copy()
                d["alpha"] = d["param_reg__alpha"].astype(float)
                d = d.sort_values("alpha")
                ax.plot(d["alpha"], d["cv_RMSE_mean"], "o-", color=color, label=f"Degree {deg}")
                ax.fill_between(d["alpha"], d["cv_RMSE_mean"] - d["cv_RMSE_std"],
                                d["cv_RMSE_mean"] + d["cv_RMSE_std"], color=color, alpha=0.15)
                best = d.loc[d["cv_RMSE_mean"].idxmin()]
                ax.plot(best["alpha"], best["cv_RMSE_mean"], "*", ms=15, color=color, mec="k")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("alpha (regularisation strength)")
            ax.set_ylabel("CV RMSE")
            ax.set_title(f"{reg} - {TARGET_LABELS[target]}  (star = best alpha)", fontsize=10)
            ax.legend()
    fig.suptitle("Effect of regularisation strength on cross-validated RMSE", fontsize=13)
    fig.tight_layout()
    return _save(fig, "polynomial_alpha_curves.png")


def plot_hyperparameter_sensitivity(cv_all):
    """KNN: CV RMSE vs k; SVR: CV RMSE heatmap over (C, gamma) at best epsilon."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for r, target in enumerate(("heating", "cooling")):
        d = cv_all[(cv_all["target"] == target) & (cv_all["model"] == "KNN")].copy()
        d["k"] = d["param_knn__n_neighbors"].astype(int)
        ax = axes[r, 0]
        for (w_, p_), g in d.groupby(["param_knn__weights", "param_knn__p"]):
            g = g.sort_values("k")
            ax.plot(g["k"], g["cv_RMSE_mean"], "o-", label=f"{w_}, p={int(float(p_))}")
        ax.set_xlabel("n_neighbors (k)")
        ax.set_ylabel("CV RMSE")
        ax.set_title(f"KNN - {TARGET_LABELS[target]}", fontsize=10)
        ax.legend(fontsize=8)

        s = cv_all[(cv_all["target"] == target) & (cv_all["model"] == "SVR-RBF")].copy()
        s["C"] = s["param_regressor__svr__C"].astype(float)
        s["eps"] = s["param_regressor__svr__epsilon"].astype(float)
        s["gamma"] = s["param_regressor__svr__gamma"].astype(str)
        best_eps = s.loc[s["cv_RMSE_mean"].idxmin(), "eps"]
        s = s[s["eps"] == best_eps]
        piv = s.pivot_table(index="gamma", columns="C", values="cv_RMSE_mean")
        ax = axes[r, 1]
        im = ax.imshow(np.log10(piv.values), aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:g}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
        ax.grid(False)
        ax.set_xlabel("C")
        ax.set_ylabel("gamma")
        ax.set_title(f"SVR-RBF CV RMSE (epsilon={best_eps:g}) - {TARGET_LABELS[target]}", fontsize=10)
        fig.colorbar(im, ax=ax, label="log10(CV RMSE)")
    fig.suptitle("Hyper-parameter sensitivity: KNN and SVR-RBF", fontsize=13)
    fig.tight_layout()
    return _save(fig, "knn_svr_hyperparameter_sensitivity.png")


def make_all_figures():
    summary, preds, cv_all = _load()
    paths = []
    for target in ("heating", "cooling"):
        paths += [
            plot_model_comparison(summary, target),
            plot_actual_vs_predicted(summary, preds, target),
            plot_residuals(preds, target),
            plot_residual_distribution(preds, target),
        ]
    paths += [
        plot_polynomial_degree_comparison(summary),
        plot_alpha_curves(cv_all),
        plot_hyperparameter_sensitivity(cv_all),
    ]
    return paths
