from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Mismo estilo visual EDA.
sns.set_theme(
    style="whitegrid", 
    context="talk", 
    palette="deep", 
    rc={
        "figure.dpi": 300, 
        "axes.grid": True, 
        "grid.alpha": 0.4,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False
    }
)

from src.preprocessing import add_age_group, build_age_group_prediction_dataset, get_feature_columns


FEEDBACK_SCORE = {
    "Excellent": 5,
    "Good": 4,
    "Average": 3,
    "Poor": 2,
    "Very Poor": 1,
}

CLASSIFICATION_PALETTE = {
    "estrategico": "#2E7D32",
    "emergente": "#F58518",
    "estable": "#4C78A8",
    "debil": "#9E9E9E",
}


def _minmax(series: pd.Series, constant_value: float = 0.5) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0)
    minimum = values.min()
    maximum = values.max()
    if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
        return pd.Series(constant_value, index=series.index)
    return (values - minimum) / (maximum - minimum)


def _prepare_transactions(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "Quantity_Sold" not in data.columns:
        raise ValueError(
            "Falta la columna obligatoria Quantity_Sold para el analisis estrategico."
        )
    if "Customer_Feedback" not in data.columns:
        data["Customer_Feedback"] = np.nan
    if "Return_Status" not in data.columns:
        data["Return_Status"] = ""

    data["Quantity_Sold"] = pd.to_numeric(data["Quantity_Sold"], errors="coerce").fillna(0)
    data["feedback_score"] = (
        data["Customer_Feedback"].astype("object").map(FEEDBACK_SCORE).fillna(3)
    )
    data["is_returned"] = (
        data["Return_Status"].fillna("").str.strip().str.lower().eq("returned")
    ).astype(int)
    return data


def _classify_strategy(
    ao: float, op: float, ao_cutoff: float, op_cutoff: float
) -> str:
    high_ao = ao >= ao_cutoff
    high_op = op >= op_cutoff
    if high_ao and high_op:
        return "estrategico"
    if not high_ao and high_op:
        return "emergente"
    if high_ao and not high_op:
        return "estable"
    return "debil"


def _plot_strategy_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    label: str,
    hue: str,
    title: str,
    path: Path,
    x_cutoff: float,
    y_cutoff: float,
    label_top_n: int = 14,
) -> None:
    plot_data = data.copy()
    plot_data["relevancia_grafica"] = (
        plot_data[x].rank(pct=True) + plot_data[y].rank(pct=True)
    )
    labels = plot_data.nlargest(label_top_n, "relevancia_grafica")

    plt.figure(figsize=(11, 7))
    ax = sns.scatterplot(
        data=plot_data,
        x=x,
        y=y,
        hue=hue,
        hue_order=list(CLASSIFICATION_PALETTE),
        palette=CLASSIFICATION_PALETTE,
        s=95,
        edgecolor="white",
        linewidth=0.7,
        alpha=0.9,
    )
    ax.axvline(x_cutoff, color="#555555", linestyle="--", linewidth=1, alpha=0.65)
    ax.axhline(y_cutoff, color="#555555", linestyle="--", linewidth=1, alpha=0.65)
    ax.text(
        x_cutoff,
        ax.get_ylim()[1],
        " Mediana aceptacion",
        va="top",
        fontsize=8,
        color="#555555",
    )
    ax.text(
        ax.get_xlim()[1],
        y_cutoff,
        "Mediana oportunidad ",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )

    for _, row in labels.iterrows():
        text = "\n".join(textwrap.wrap(str(row[label]), width=22))
        ax.annotate(
            text,
            (row[x], row[y]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            alpha=0.9,
            bbox={
                "boxstyle": "round,pad=0.2",
                "fc": "white",
                "ec": "none",
                "alpha": 0.7,
            },
        )

    ax.set_title(title)
    ax.set_xlabel("Aceptación observada")
    ax.set_ylabel("Oportunidad predicha")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    ax.legend(title="Clasificación", loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def run_experimental_validation(
    df: pd.DataFrame,
    analytical_df: pd.DataFrame,
    X: pd.DataFrame,
    best_model,
    graphs_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Contrasta aceptación observada con oportunidad predicha por material."""
    transactions = _prepare_transactions(df)
    predicted = analytical_df[["Category_Name", "Material", "total_quantity_sold"]].copy()
    predicted["predicted_quantity"] = np.clip(
        np.expm1(best_model.predict(X)), a_min=0, a_max=None
    )

    observed = (
        transactions.groupby(["Material", "Category_Name"], dropna=False)
        .agg(
            ventas_reales=("Quantity_Sold", "sum"),
            feedback_promedio=("feedback_score", "mean"),
            tasa_de_devolucion=("is_returned", "mean"),
        )
        .reset_index()
    )
    observed["ventas_normalizadas"] = _minmax(observed["ventas_reales"])
    observed["feedback_normalizado"] = _minmax(observed["feedback_promedio"])
    observed["devolucion_normalizada"] = _minmax(
        observed["tasa_de_devolucion"], constant_value=0
    )
    # La aceptación observada combina ventas, feedback y devoluciones en una misma escala.
    observed["aceptacion_observada"] = (
        0.5 * observed["ventas_normalizadas"]
        + 0.3 * observed["feedback_normalizado"]
        - 0.2 * observed["devolucion_normalizada"]
    )

    opportunity = (
        predicted.groupby(["Material", "Category_Name"], dropna=False)["predicted_quantity"]
        .mean()
        .reset_index(name="oportunidad_predicha")
    )

    result = observed.merge(opportunity, on=["Material", "Category_Name"], how="left")
    result["oportunidad_predicha"] = result["oportunidad_predicha"].fillna(0)
    ao_cutoff = result["aceptacion_observada"].median()
    op_cutoff = result["oportunidad_predicha"].median()
    result["clasificacion_estrategica"] = result.apply(
        lambda row: _classify_strategy(
            row["aceptacion_observada"],
            row["oportunidad_predicha"],
            ao_cutoff,
            op_cutoff,
        ),
        axis=1,
    )
    result["etiqueta_grafico"] = (
        result["Material"].fillna("Sin dato").astype(str)
        + " / "
        + result["Category_Name"].fillna("Sin dato").astype(str)
    )

    result = result.sort_values(
        ["oportunidad_predicha", "aceptacion_observada"], ascending=False
    )
    result.to_csv(tables_dir / "validacion_experimental_material_categoria.csv", index=False)
    _plot_strategy_scatter(
        result,
        "aceptacion_observada",
        "oportunidad_predicha",
        "etiqueta_grafico",
        "clasificacion_estrategica",
        "Validación experimental: aceptación observada vs oportunidad predicha",
        graphs_dir / "validacion_experimental_material_categoria.png",
        ao_cutoff,
        op_cutoff,
    )
    return result


def run_age_group_strategic_matrix(
    df: pd.DataFrame, best_model, graphs_dir: Path, tables_dir: Path
) -> pd.DataFrame:
    """Construye la matriz estrategica por material y grupo etario."""
    transactions = add_age_group(_prepare_transactions(df))
    observed = (
        transactions.groupby(["Material", "age_group"], dropna=False)
        .agg(
            ventas_reales=("Quantity_Sold", "sum"),
            feedback_promedio=("feedback_score", "mean"),
            tasa_de_devolucion=("is_returned", "mean"),
        )
        .reset_index()
    )
    observed["ventas_normalizadas"] = _minmax(observed["ventas_reales"])
    observed["feedback_normalizado"] = _minmax(observed["feedback_promedio"])
    observed["devolucion_normalizada"] = _minmax(
        observed["tasa_de_devolucion"], constant_value=0
    )
    observed["AO"] = (
        0.5 * observed["ventas_normalizadas"]
        + 0.3 * observed["feedback_normalizado"]
        - 0.2 * observed["devolucion_normalizada"]
    )

    age_dataset = build_age_group_prediction_dataset(df)
    X_age, _, _, _ = get_feature_columns(age_dataset)
    prediction_rows = age_dataset[["Material", "age_group"]].copy()
    prediction_rows["cantidad_predicha"] = np.clip(
        np.expm1(best_model.predict(X_age)), a_min=0, a_max=None
    )
    opportunity = (
        prediction_rows.groupby(["Material", "age_group"], dropna=False)["cantidad_predicha"]
        .mean()
        .reset_index(name="OP")
    )

    matrix = observed.merge(opportunity, on=["Material", "age_group"], how="left")
    matrix["OP"] = matrix["OP"].fillna(0)
    # Se usa el mismo criterio de medianas para clasificar cada grupo etario.
    ao_cutoff = matrix["AO"].median()
    op_cutoff = matrix["OP"].median()
    matrix["clasificacion_estrategica"] = matrix.apply(
        lambda row: _classify_strategy(row["AO"], row["OP"], ao_cutoff, op_cutoff),
        axis=1,
    )
    matrix["etiqueta_grafico"] = (
        matrix["Material"].fillna("Sin dato").astype(str)
        + " / "
        + matrix["age_group"].fillna("Sin dato").astype(str)
    )
    matrix = matrix.sort_values(["OP", "AO"], ascending=False)
    matrix.to_csv(
        tables_dir / "matriz_aceptacion_oportunidad_grupo_etario.csv",
        index=False,
    )

    _plot_strategy_scatter(
        matrix,
        "AO",
        "OP",
        "etiqueta_grafico",
        "clasificacion_estrategica",
        "Matriz de aceptacion y oportunidad por grupo etario",
        graphs_dir / "matriz_aceptacion_oportunidad_grupo_etario.png",
        ao_cutoff,
        op_cutoff,
    )

    heatmap_data = matrix.pivot_table(
        index="Material",
        columns="age_group",
        values="OP",
        aggfunc="mean",
    )
    plt.figure(figsize=(10, 6))
    ax = sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="YlGnBu")
    plt.title("Oportunidad predicha por material y grupo etario")
    plt.xlabel("Grupo etario")
    plt.ylabel("Material")
    ax.set_yticklabels([textwrap.fill(label.get_text(), 18) for label in ax.get_yticklabels()])
    plt.tight_layout()
    plt.savefig(graphs_dir / "heatmap_oportunidad_grupo_etario.png", dpi=180, bbox_inches="tight")
    plt.close()

    return matrix
