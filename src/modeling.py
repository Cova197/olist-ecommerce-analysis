from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

RegressorModel = DummyRegressor | LinearRegression | RandomForestRegressor
ClassifierModel = DummyClassifier | LogisticRegression | RandomForestClassifier


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> DummyRegressor:
    model = DummyRegressor(strategy="mean")
    model.fit(X_train, y_train)
    return model


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42
) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=200, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict[str, list] | None = None,
    cv: int = 5,
    random_state: int = 42,
) -> GridSearchCV:
    """Recherche du meilleur jeu d'hyperparamètres par validation croisée (grid search).

    Contrairement à `train_random_forest` (paramètres par défaut fixes), chaque
    combinaison du `param_grid` est évaluée par CV à `cv` plis ; le modèle final
    (`.best_estimator_`) est réentraîné sur tout `X_train` avec les meilleurs
    paramètres trouvés (`.best_params_`).
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [100, 200, 400],
            "max_depth": [3, 5, 10, None],
            "min_samples_leaf": [1, 2, 4],
        }
    model = RandomForestRegressor(random_state=random_state)
    search = GridSearchCV(model, param_grid, cv=cv, scoring="r2", n_jobs=-1)
    search.fit(X_train, y_train)
    return search


def evaluate_regression(model: RegressorModel, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    y_pred = model.predict(X)
    return {
        "r2": r2_score(y, y_pred),
        "mae": mean_absolute_error(y, y_pred),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
    }


def coefficients_report(model: LinearRegression, feature_names: Iterable[str]) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": model.coef_,
            }
        )
        .sort_values("coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )


def feature_importance_report(model: RandomForestRegressor, feature_names: Iterable[str]) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_model(model: RegressorModel | ClassifierModel, path: Path | str) -> None:
    joblib.dump(model, path)


# --- Classification (binary target) ---


def train_baseline_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> DummyClassifier:
    model = DummyClassifier(strategy="most_frequent")
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series, class_weight: str | dict | None = None, max_iter: int = 1000
) -> LogisticRegression:
    model = LogisticRegression(class_weight=class_weight, max_iter=max_iter)
    model.fit(X_train, y_train)
    return model


def train_random_forest_classifier(
    X_train: pd.DataFrame, y_train: pd.Series, class_weight: str | dict | None = None, random_state: int = 42
) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=200, class_weight=class_weight, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def tune_random_forest_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_distributions: dict[str, list] | None = None,
    n_iter: int = 15,
    cv: int = 3,
    scoring: str = "roc_auc",
    class_weight: str | dict | None = None,
    random_state: int = 42,
) -> RandomizedSearchCV:
    """Recherche aléatoire d'hyperparamètres (moins coûteuse qu'un grid search complet,
    adaptée aux datasets plus volumineux comme Olist). `.best_estimator_` est le modèle
    final, déjà réentraîné sur tout `X_train`.
    """
    if param_distributions is None:
        param_distributions = {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [3, 5, 10, 20, None],
            "min_samples_leaf": [1, 2, 4, 8],
        }
    model = RandomForestClassifier(class_weight=class_weight, random_state=random_state)
    search = RandomizedSearchCV(
        model,
        param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_classification(
    model: ClassifierModel, X: pd.DataFrame, y: pd.Series, positive_label: bool | str = True
) -> dict[str, float]:
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, pos_label=positive_label, zero_division=0),
        "recall": recall_score(y, y_pred, pos_label=positive_label, zero_division=0),
        "f1": f1_score(y, y_pred, pos_label=positive_label, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        col = classes.index(positive_label)
        y_proba = model.predict_proba(X)[:, col]
        metrics["roc_auc"] = roc_auc_score(y == positive_label, y_proba)
    return metrics


def confusion_matrix_report(
    model: ClassifierModel, X: pd.DataFrame, y: pd.Series, positive_label: bool | str = True
) -> pd.DataFrame:
    y_pred = model.predict(X)
    labels = [not positive_label, positive_label]
    cm = confusion_matrix(y, y_pred, labels=labels)
    return pd.DataFrame(
        cm,
        index=[f"Reel: {label}" for label in labels],
        columns=[f"Predit: {label}" for label in labels],
    )


def classification_coefficients_report(
    model: LogisticRegression, feature_names: Iterable[str]
) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": model.coef_[0],
            }
        )
        .sort_values("coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )


def classification_feature_importance_report(
    model: RandomForestClassifier, feature_names: Iterable[str]
) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
