from __future__ import annotations

import optuna
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from weather_platform.modeling.types import ModelFamily, TargetGroup


def _preprocessor(*, scale: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(numeric_steps),
                make_column_selector(dtype_include="number"),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                make_column_selector(dtype_exclude="number"),
            ),
        ],
        verbose_feature_names_out=False,
    )


def build_candidate(
    *,
    target_group: TargetGroup,
    family: ModelFamily,
    parameters: dict[str, float | int],
    random_seed: int,
) -> Pipeline:
    if family is ModelFamily.LINEAR:
        alpha = float(parameters.get("alpha", 1.0))
        estimator: object
        if target_group is TargetGroup.CONDITION:
            estimator = LogisticRegression(
                C=1.0 / max(alpha, 1e-12),
                class_weight="balanced",
                max_iter=2000,
                random_state=random_seed,
            )
        else:
            estimator = Ridge(alpha=alpha)
        return Pipeline([("preprocess", _preprocessor(scale=True)), ("model", estimator)])

    if family is ModelFamily.HIST_GRADIENT_BOOSTING:
        common = {
            "learning_rate": float(parameters.get("learning_rate", 0.1)),
            "max_leaf_nodes": int(parameters.get("max_leaf_nodes", 31)),
            "random_state": random_seed,
        }
        if target_group is TargetGroup.CONDITION:
            estimator = HistGradientBoostingClassifier(class_weight="balanced", **common)
        else:
            base = HistGradientBoostingRegressor(**common)
            estimator = (
                MultiOutputRegressor(base) if target_group is TargetGroup.TEMPERATURE else base
            )
        return Pipeline([("preprocess", _preprocessor(scale=False)), ("model", estimator)])

    if family is ModelFamily.CATBOOST:
        cat_common = {
            "depth": int(parameters.get("depth", 6)),
            "learning_rate": float(parameters.get("learning_rate", 0.1)),
            "iterations": int(parameters.get("iterations", 300)),
            "random_seed": random_seed,
            "verbose": False,
            "thread_count": 1,
            "allow_writing_files": False,
        }
        if target_group is TargetGroup.CONDITION:
            estimator = CatBoostClassifier(
                auto_class_weights="Balanced",
                loss_function="MultiClass",
                **cat_common,
            )
        else:
            base = CatBoostRegressor(loss_function="RMSE", **cat_common)
            estimator = (
                MultiOutputRegressor(base) if target_group is TargetGroup.TEMPERATURE else base
            )
        return Pipeline([("preprocess", _preprocessor(scale=False)), ("model", estimator)])
    raise ValueError(f"Unsupported model family: {family}")


def candidate_parameters(
    family: ModelFamily,
    trial: optuna.Trial,
    search_spaces: dict[str, float],
) -> dict[str, float | int]:
    suggest_float = trial.suggest_float
    suggest_int = trial.suggest_int
    if family is ModelFamily.LINEAR:
        return {
            "alpha": suggest_float(
                "alpha",
                search_spaces["linear_alpha_min"],
                search_spaces["linear_alpha_max"],
                log=True,
            )
        }
    if family is ModelFamily.HIST_GRADIENT_BOOSTING:
        return {
            "learning_rate": suggest_float(
                "learning_rate",
                search_spaces["hist_learning_rate_min"],
                search_spaces["hist_learning_rate_max"],
                log=True,
            ),
            "max_leaf_nodes": suggest_int(
                "max_leaf_nodes",
                int(search_spaces["hist_max_leaf_nodes_min"]),
                int(search_spaces["hist_max_leaf_nodes_max"]),
            ),
        }
    if family is ModelFamily.CATBOOST:
        return {
            "depth": suggest_int(
                "depth",
                int(search_spaces["catboost_depth_min"]),
                int(search_spaces["catboost_depth_max"]),
            ),
            "learning_rate": suggest_float(
                "learning_rate",
                search_spaces["catboost_learning_rate_min"],
                search_spaces["catboost_learning_rate_max"],
                log=True,
            ),
        }
    raise ValueError(f"Unsupported model family: {family}")
