"""Pipelines and hyper-parameter grids for the non-linear / kernel models.

Every preprocessing step (scaling, polynomial expansion) lives inside an sklearn
Pipeline, so during GridSearchCV it is re-fitted on the training folds only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from .config import RANDOM_STATE


@dataclass
class ExperimentSpec:
    name: str
    family: str  # "Polynomial", "SVR", "KNN"
    estimator: object
    param_grid: dict
    degree: int | None = None
    regularizer: str | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)


def build_poly_pipeline(degree: int, regularizer: str) -> Pipeline:
    """StandardScaler -> PolynomialFeatures -> StandardScaler -> Ridge/Lasso.

    The second scaler puts all expanded terms (x, x^2, x_i*x_j, ...) on the same
    scale so that the L1/L2 penalty treats them comparably.
    """
    if regularizer == "ridge":
        reg = Ridge(random_state=RANDOM_STATE)
    elif regularizer == "lasso":
        reg = Lasso(max_iter=200_000, tol=1e-3, random_state=RANDOM_STATE)
    else:
        raise ValueError("regularizer must be 'ridge' or 'lasso'")
    return Pipeline(
        [
            ("scaler_in", StandardScaler()),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler_poly", StandardScaler()),
            ("reg", reg),
        ]
    )


def build_svr_pipeline() -> TransformedTargetRegressor:
    """StandardScaler -> SVR(rbf), with the target standardised internally.

    Standardising y makes C and epsilon scale-free. Predictions are returned in
    the original units (kWh-equivalent load units of the dataset).
    """
    inner = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", cache_size=500))])
    return TransformedTargetRegressor(regressor=inner, transformer=StandardScaler())


def build_knn_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsRegressor())])


def get_experiment_specs() -> list[ExperimentSpec]:
    ridge_alphas = np.logspace(-6, 3, 19)
    lasso_alphas = np.logspace(-3, 0.5, 8)

    specs: list[ExperimentSpec] = []
    for degree in (2, 3):
        specs.append(
            ExperimentSpec(
                name=f"Poly{degree}-Ridge",
                family="Polynomial",
                estimator=build_poly_pipeline(degree, "ridge"),
                param_grid={"reg__alpha": ridge_alphas},
                degree=degree,
                regularizer="Ridge",
            )
        )
        specs.append(
            ExperimentSpec(
                name=f"Poly{degree}-Lasso",
                family="Polynomial",
                estimator=build_poly_pipeline(degree, "lasso"),
                param_grid={"reg__alpha": lasso_alphas},
                degree=degree,
                regularizer="Lasso",
            )
        )

    specs.append(
        ExperimentSpec(
            name="SVR-RBF",
            family="SVR",
            estimator=build_svr_pipeline(),
            param_grid={
                "regressor__svr__C": [1, 10, 100, 300],
                "regressor__svr__gamma": [0.01, 0.03, 0.1, 0.3, 1.0],
                "regressor__svr__epsilon": [0.005, 0.01, 0.05, 0.1],
            },
            notes="epsilon is expressed in standardised-target units",
        )
    )
    specs.append(
        ExperimentSpec(
            name="KNN",
            family="KNN",
            estimator=build_knn_pipeline(),
            param_grid={
                "knn__n_neighbors": [1, 2, 3, 4, 5, 7, 9, 11, 15, 20],
                "knn__weights": ["uniform", "distance"],
                "knn__p": [1, 2],
            },
        )
    )
    return specs
