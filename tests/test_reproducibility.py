import numpy as np
import pytest

from src.data_loader import load_dataset
from src.models import LinearRegressionModel, XGBoostRegressionModel
from src.preprocessing import (
    build_analytical_dataset,
    get_feature_columns,
    temporal_train_test_split,
)
from src.evaluation import evaluate_model


@pytest.fixture(scope="module")
def prepared_data():
    raw = load_dataset()
    analytical = build_analytical_dataset(raw)
    X, y, numeric, categorical = get_feature_columns(analytical)
    split = temporal_train_test_split(X, y)
    return raw, analytical, numeric, categorical, split


def test_dataset_dimensions(prepared_data):
    raw, analytical, _, _, _ = prepared_data

    assert raw.shape == (17000, 23)
    assert analytical.shape == (750, 16)


def test_temporal_split_dimensions(prepared_data):
    _, analytical, _, _, split = prepared_data
    X_train, X_test, y_train, y_test = split

    assert len(X_train) == 600
    assert len(X_test) == 150
    assert len(y_train) == 600
    assert len(y_test) == 150

    assert tuple(analytical.iloc[599][["year", "month"]]) == (2024, 11)
    assert tuple(analytical.iloc[600][["year", "month"]]) == (2024, 12)


def test_linear_regression_results(prepared_data):
    _, _, numeric, categorical, split = prepared_data
    X_train, X_test, y_train, y_test = split

    model = LinearRegressionModel(numeric, categorical)
    model.fit(X_train, y_train)
    metrics = evaluate_model(
        "Regresion Lineal Multiple",
        model,
        X_test,
        y_test,
    )

    assert metrics["MAE"] == pytest.approx(0.1599860326, abs=1e-8)
    assert metrics["RMSE"] == pytest.approx(0.2606144895, abs=1e-8)
    assert metrics["R2"] == pytest.approx(0.7718002465, abs=1e-8)


def test_xgboost_results(prepared_data):
    _, _, numeric, categorical, split = prepared_data
    X_train, X_test, y_train, y_test = split

    model = XGBoostRegressionModel(numeric, categorical)
    model.fit(X_train, y_train)
    metrics = evaluate_model(
        "XGBoost Regressor",
        model,
        X_test,
        y_test,
    )

    assert metrics["MAE"] == pytest.approx(0.1729340123, abs=1e-6)
    assert metrics["RMSE"] == pytest.approx(0.2999634448, abs=1e-6)
    assert metrics["R2"] == pytest.approx(0.6976884636, abs=1e-6)