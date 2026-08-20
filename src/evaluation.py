import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(
    model_name: str, model, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float | str]:
    """Calcula las metricas predictivas en escala log y escala original."""
    predictions = model.predict(X_test)
    y_original = np.clip(np.expm1(y_test), a_min=0, a_max=None)
    predictions_original = np.clip(np.expm1(predictions), a_min=0, a_max=None)

    return {
        "modelo": model_name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
        "MAE_original": mean_absolute_error(y_original, predictions_original),
        "RMSE_original": np.sqrt(mean_squared_error(y_original, predictions_original)),
    }


def print_metrics(results: list[dict[str, float | str]]) -> pd.DataFrame:
    comparison = pd.DataFrame(results).sort_values(
        ["RMSE", "MAE"], ascending=[True, True]
    )
    display_columns = ["modelo", "MAE", "RMSE", "R2", "MAE_original", "RMSE_original"]
    print("Métricas predictivas sobre log1p(total_quantity_sold):")
    print(comparison[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        "\nLectura: el modelo ganador se define por el menor RMSE en escala log. "
        "MAE_original y RMSE_original son complementarios en unidades de cantidad vendida. "
    )
    return comparison
