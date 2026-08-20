import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


TARGET_COLUMN = "target_log_quantity"
REQUIRED_COLUMNS = ["Order_Date", "Category_Name", "Material", "Quantity_Sold"]
OPTIONAL_NUMERIC_COLUMNS = [
    "Age",
    "Unit_Price ($)",
    "Manufacturing_Emission (kg CO2)",
    "Water_Usage (liters)",
    "Percentage_Recycled_Material (%)",
    "Carbon_Offset_Investment ($)",
]

NUMERIC_FEATURES = [
    "year",
    "month",
    "avg_unit_price",
    "order_count",
    "avg_age",
    "return_rate",
    "avg_emissions",
    "avg_water_usage",
    "avg_recycled_percentage",
    "avg_carbon_offset",
]

CATEGORICAL_FEATURES = ["Category_Name", "Material", "eco_certification_mode"]


def _mode_or_unknown(series: pd.Series) -> object:
    values = series.dropna()
    if values.empty:
        return "Unknown"
    return values.mode().iloc[0]


def _prepare_base_transactions(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    missing_required = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_required:
        raise ValueError(
            "Faltan columnas obligatorias para construir el dataset analitico: "
            + ", ".join(missing_required)
        )

    for column in OPTIONAL_NUMERIC_COLUMNS:
        if column not in data.columns:
            data[column] = np.nan

    if "Return_Status" not in data.columns:
        data["Return_Status"] = ""
    if "Eco_Certification" not in data.columns:
        data["Eco_Certification"] = "Unknown"
    if "Order_ID" not in data.columns:
        data["Order_ID"] = np.arange(len(data))

    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")
    data = data.dropna(subset=["Order_Date", "Category_Name", "Material"])

    data["year"] = data["Order_Date"].dt.year
    data["month"] = data["Order_Date"].dt.month

    for column in ["Quantity_Sold"] + OPTIONAL_NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["is_returned"] = (
        data["Return_Status"].fillna("").str.strip().str.lower().eq("returned")
    ).astype(int)
    return data


def _aggregate_transactions(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    grouped = (
        data.groupby(group_columns, dropna=False)
        .agg(
            total_quantity_sold=("Quantity_Sold", "sum"),
            avg_unit_price=("Unit_Price ($)", "mean"),
            order_count=("Order_ID", "nunique"),
            avg_age=("Age", "mean"),
            return_rate=("is_returned", "mean"),
            avg_emissions=("Manufacturing_Emission (kg CO2)", "mean"),
            avg_water_usage=("Water_Usage (liters)", "mean"),
            avg_recycled_percentage=("Percentage_Recycled_Material (%)", "mean"),
            avg_carbon_offset=("Carbon_Offset_Investment ($)", "mean"),
            eco_certification_mode=("Eco_Certification", _mode_or_unknown),
        )
        .reset_index()
    )
    # Se usa log1p para suavizar la escala de demanda sin perder registros con cero.
    grouped["target_log_quantity"] = np.log1p(grouped["total_quantity_sold"].clip(lower=0))
    # Se conserva solo como referencia descriptiva; no entra al modelo.
    grouped["quantity_per_order"] = grouped["total_quantity_sold"] / grouped[
        "order_count"
    ].replace(0, np.nan)
    return grouped.sort_values(["year", "month"]).reset_index(drop=True)


def build_analytical_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Construye el dataset agregado usado por los modelos predictivos."""
    data = _prepare_base_transactions(df)

    return _aggregate_transactions(data, ["year", "month", "Category_Name", "Material"])


def add_age_group(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "Age" not in data.columns:
        data["Age"] = np.nan
    age = pd.to_numeric(data["Age"], errors="coerce")
    data["age_group"] = pd.cut(
        age,
        bins=[17, 25, 35, 45, 55, np.inf],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
        right=True,
    )
    data["age_group"] = data["age_group"].astype("object").fillna("Sin dato")
    return data


def build_age_group_prediction_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Prepara el dataset agregado para la matriz por grupo etario."""
    data = _prepare_base_transactions(df)
    data = add_age_group(data)
    return _aggregate_transactions(
        data, ["year", "month", "Category_Name", "Material", "age_group"]
    )


def get_feature_columns(
    analytical_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Separa predictores, objetivo y listas de columnas del modelo."""
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = analytical_df[features].copy()
    y = analytical_df[TARGET_COLUMN].copy()
    return X, y, NUMERIC_FEATURES, CATEGORICAL_FEATURES

# La partición respeta el orden temporal para evitar mezclar pasado y futuro.
def temporal_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = 0.8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide manteniendo el orden temporal cuando hay suficientes filas."""
    if len(X) < 10:
        return train_test_split(X, y, test_size=0.2, random_state=random_state)

    split_index = int(len(X) * train_size)
    if split_index <= 0 or split_index >= len(X):
        return train_test_split(X, y, test_size=0.2, random_state=random_state)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]
    return X_train, X_test, y_train, y_test
