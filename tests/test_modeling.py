import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.modeling import (
    classification_coefficients_report,
    classification_feature_importance_report,
    coefficients_report,
    confusion_matrix_report,
    evaluate_classification,
    evaluate_regression,
    feature_importance_report,
    save_model,
    train_baseline,
    train_baseline_classifier,
    train_linear_regression,
    train_logistic_regression,
    train_random_forest,
    train_random_forest_classifier,
    tune_random_forest,
    tune_random_forest_classifier,
)


def _regression_data():
    X = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, 0, -1, dtype=float)})
    y = 3 * X["a"] + 2  # noiseless, perfectly learnable by linear regression
    return X, y


def _classification_data():
    X = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, 0, -1, dtype=float)})
    y = pd.Series([a >= 10 for a in X["a"]])
    return X, y


def test_train_baseline_predicts_train_mean():
    X, y = _regression_data()
    model = train_baseline(X, y)

    preds = model.predict(X)
    assert np.allclose(preds, y.mean())


def test_train_linear_regression_recovers_known_relationship():
    X, y = _regression_data()
    model = train_linear_regression(X, y)

    assert model.predict(X[:1])[0] == pytest.approx(y.iloc[0])


def test_train_random_forest_returns_fitted_regressor():
    X, y = _regression_data()
    model = train_random_forest(X, y)

    assert isinstance(model, RandomForestRegressor)
    assert model.predict(X).shape == (len(X),)


def test_evaluate_regression_perfect_predictions_score_r2_one():
    X, y = _regression_data()
    model = train_linear_regression(X, y)

    metrics = evaluate_regression(model, X, y)

    assert metrics["r2"] > 0.999
    assert metrics["mae"] < 1e-6
    assert metrics["rmse"] < 1e-6


def test_coefficients_report_sorted_by_absolute_value():
    X, y = _regression_data()
    model = train_linear_regression(X, y)

    report = coefficients_report(model, X.columns)

    assert set(report["feature"]) == set(X.columns)
    assert report["coefficient"].abs().is_monotonic_decreasing


def test_feature_importance_report_sums_close_to_one():
    X, y = _regression_data()
    model = train_random_forest(X, y)

    report = feature_importance_report(model, X.columns)

    assert set(report["feature"]) == set(X.columns)
    assert abs(report["importance"].sum() - 1.0) < 1e-6
    assert report["importance"].is_monotonic_decreasing


def test_save_model_round_trips_with_joblib(tmp_path):
    X, y = _regression_data()
    model = train_linear_regression(X, y)
    path = tmp_path / "model.joblib"

    save_model(model, path)
    import joblib

    reloaded = joblib.load(path)
    assert np.allclose(reloaded.predict(X), model.predict(X))


def test_tune_random_forest_returns_best_estimator_fitted_on_all_data():
    X, y = _regression_data()

    search = tune_random_forest(
        X, y, param_grid={"n_estimators": [10, 20], "max_depth": [2, None]}, cv=2
    )

    assert search.best_params_ is not None
    assert isinstance(search.best_estimator_, RandomForestRegressor)
    assert search.best_estimator_.predict(X).shape == (len(X),)


# --- Classification ---


def test_train_baseline_classifier_predicts_most_frequent_class():
    X, y = _classification_data()
    model = train_baseline_classifier(X, y)

    assert set(model.predict(X)) == {y.mode()[0]}


def test_train_logistic_regression_separates_known_classes():
    X, y = _classification_data()
    model = train_logistic_regression(X, y)

    accuracy = (model.predict(X) == y).mean()
    assert accuracy > 0.9


def test_train_random_forest_classifier_returns_fitted_model():
    X, y = _classification_data()
    model = train_random_forest_classifier(X, y)

    assert isinstance(model, RandomForestClassifier)
    assert set(model.predict(X)) <= {True, False}


def test_evaluate_classification_metrics_in_valid_range():
    X, y = _classification_data()
    model = train_logistic_regression(X, y)

    metrics = evaluate_classification(model, X, y, positive_label=True)

    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0


def test_confusion_matrix_report_has_expected_shape():
    X, y = _classification_data()
    model = train_logistic_regression(X, y)

    cm = confusion_matrix_report(model, X, y, positive_label=True)

    assert cm.shape == (2, 2)
    assert cm.values.sum() == len(y)


def test_classification_coefficients_report_sorted_by_absolute_value():
    X, y = _classification_data()
    model = train_logistic_regression(X, y)

    report = classification_coefficients_report(model, X.columns)

    assert report["coefficient"].abs().is_monotonic_decreasing


def test_classification_feature_importance_report_sums_close_to_one():
    X, y = _classification_data()
    model = train_random_forest_classifier(X, y)

    report = classification_feature_importance_report(model, X.columns)

    assert abs(report["importance"].sum() - 1.0) < 1e-6


def test_tune_random_forest_classifier_returns_best_estimator_fitted_on_all_data():
    X, y = _classification_data()

    search = tune_random_forest_classifier(
        X, y, param_distributions={"n_estimators": [10, 20], "max_depth": [2, None]}, n_iter=2, cv=2
    )

    assert search.best_params_ is not None
    assert isinstance(search.best_estimator_, RandomForestClassifier)
