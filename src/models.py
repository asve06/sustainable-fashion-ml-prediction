import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError(
        "No se pudo importar xgboost. Instala las dependencias con: pip install -r requirements.txt"
    ) from exc


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Construye el preprocesamiento comun para los modelos."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


class LinearRegressionModel:
    """Regresion lineal multiple, incluyendo preprocesamiento ."""

    def __init__(self, numeric_features: list[str], categorical_features: list[str]) -> None:
        self.name = "Regresion Lineal Multiple"
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", LinearRegression()),
            ]
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LinearRegressionModel":
        self.pipeline.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)

    def interpret(self, top_n: int = 10) -> pd.DataFrame:
        return _interpret_pipeline(self.pipeline, top_n=top_n)

    def get_pipeline(self) -> Pipeline:
        return self.pipeline


class XGBoostRegressionModel:
    """XGBoost Regressor con preprocesamiento incluido."""

    def __init__(self, numeric_features: list[str], categorical_features: list[str]) -> None:
        self.name = "XGBoost Regressor"
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                (
                    "model",
                    XGBRegressor(
                        objective="reg:squarederror",
                        n_estimators=120,
                        max_depth=3,
                        learning_rate=0.08,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "XGBoostRegressionModel":
        self.pipeline.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)

    def interpret(self, top_n: int = 10) -> pd.DataFrame:
        return _interpret_pipeline(self.pipeline, top_n=top_n)

    def get_pipeline(self) -> Pipeline:
        return self.pipeline


def _get_feature_names(pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    return preprocessor.get_feature_names_out()


def _get_pipeline(model):
    if hasattr(model, "get_pipeline"):
        return model.get_pipeline()
    return model


def _interpret_pipeline(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame:
    feature_names = _get_feature_names(pipeline)
    model = pipeline.named_steps["model"]

    if hasattr(model, "coef_"):
        values = model.coef_
        metric_name = "coeficiente_abs"
        ranking = pd.DataFrame(
            {
                "predictor": feature_names,
                "valor": values,
                metric_name: abs(values),
            }
        ).sort_values(metric_name, ascending=False)
        return ranking[["predictor", "valor", metric_name]].head(top_n)

    if hasattr(model, "feature_importances_"):
        ranking = pd.DataFrame(
            {
                "predictor": feature_names,
                "importancia": model.feature_importances_,
            }
        ).sort_values("importancia", ascending=False)
        return ranking.head(top_n)

    return pd.DataFrame()


def interpret_model(model, top_n: int = 10) -> pd.DataFrame:
    if hasattr(model, "interpret"):
        return model.interpret(top_n=top_n)
    return _interpret_pipeline(_get_pipeline(model), top_n=top_n)


def save_interpretation_plot(
    interpretation: pd.DataFrame,
    value_column: str,
    title: str,
    path,
    top_n: int = 10,
) -> None:
    """Guarda grafico horizontal de coeficientes/importancias ya calculadas."""
    if interpretation.empty or value_column not in interpretation.columns:
        return

    plot_data = interpretation.head(top_n).copy()
    plot_data["predictor_limpio"] = (
        plot_data["predictor"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
        .str.replace("eco_certification_mode_", "Eco_Certification_Mode_", regex=False)
    )
    plot_data = plot_data.sort_values(value_column, ascending=True)

    plt.figure(figsize=(10, max(5, 0.42 * len(plot_data) + 1.8)))
    ax = sns.barplot(data=plot_data, x=value_column, y="predictor_limpio", color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel(value_column.replace("_", " "))
    ax.set_ylabel("Predictor")
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def save_signed_coefficients_plot(
    interpretation: pd.DataFrame,
    title: str,
    path,
    top_n: int = 10,
) -> None:
    """Guarda un grafico horizontal de coeficientes conservando signo positivo/negativo."""
    if interpretation.empty or "valor" not in interpretation.columns:
        return

    plot_data = interpretation.head(top_n).copy()
    label_column = "predictor_limpio" if "predictor_limpio" in plot_data.columns else "predictor"
    plot_data = plot_data.sort_values("valor", ascending=True)
    plot_data["direccion"] = plot_data["valor"].apply(lambda value: "Positiva" if value > 0 else "Negativa")
    colors = plot_data["direccion"].map({"Positiva": "#2E7D32", "Negativa": "#C62828"})

    plt.figure(figsize=(11, max(5, 0.48 * len(plot_data) + 1.8)))
    bars = plt.barh(plot_data[label_column], plot_data["valor"], color=colors)
    plt.axvline(0, color="#333333", linewidth=1)
    plt.title(title)
    plt.xlabel("coeficiente")
    plt.ylabel("Predictor")
    plt.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)

    for bar, value in zip(bars, plot_data["valor"]):
        label_x = value + (0.006 if value >= 0 else -0.006)
        ha = "left" if value >= 0 else "right"
        plt.text(label_x, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", ha=ha, fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
