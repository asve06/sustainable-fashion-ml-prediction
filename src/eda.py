from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Config graficos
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


SUSTAINABILITY_COLUMNS = [
    "Manufacturing_Emission (kg CO2)",
    "Water_Usage (liters)",
    "Percentage_Recycled_Material (%)",
]


def ensure_results_dirs(base_dir: str = "resultados") -> dict[str, tuple[Path, Path]]:
    """Crea las carpetas de resultados por tipo de analisis."""
    base_path = Path(base_dir)
    result_groups = {
        "eda": "eda",
        "modeling": "modelado_evaluacion",
        "validation": "validacion_exp_est",
        "strategic": "validacion_exp_est",
    }
    result_dirs = {}
    for key, group_dir in result_groups.items():
        graphs_dir = base_path / group_dir / "graficos"
        tables_dir = base_path / group_dir / "tablas"
        graphs_dir.mkdir(parents=True, exist_ok=True)
        tables_dir.mkdir(parents=True, exist_ok=True)
        result_dirs[key] = (graphs_dir, tables_dir)
    return result_dirs


def _to_numeric(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


def _short_label(value: object, width: int = 28) -> str:
    text = "Sin dato" if pd.isna(value) else str(value)
    return "\n".join(textwrap.wrap(text, width=width))


def _format_quantity(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def _save_horizontal_barplot(
    data: pd.DataFrame,
    label_column: str,
    value_column: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    top_n: int = 15,
) -> None:
    plot_data = data.sort_values(value_column, ascending=False).head(top_n).copy()
    plot_data["label_grafico"] = plot_data[label_column].map(_short_label)

    height = max(5, min(10, 0.42 * len(plot_data) + 1.8))
    plt.figure(figsize=(11, height))
    ax = sns.barplot(
        data=plot_data,
        x=value_column,
        y="label_grafico",
        color="#4C78A8",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.bar_label(
        ax.containers[0],
        labels=[_format_quantity(v) for v in plot_data[value_column]],
        padding=4,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def run_initial_eda(df: pd.DataFrame, graphs_dir: Path, tables_dir: Path) -> None:
    """Genera una exploracion inicial y guarda tablas y graficos base."""
    data = df.copy()
    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")
    data = _to_numeric(data, ["Quantity_Sold"] + SUSTAINABILITY_COLUMNS)

    print(
        f"Forma del dataset transaccional: "
        f"{data.shape[0]:,} filas x {data.shape[1]:,} columnas"
    )
    print("\nResumen de columnas:")
    summary = pd.DataFrame(
        {
            "columna": data.columns,
            "tipo": [str(dtype) for dtype in data.dtypes],
            "nulos": data.isna().sum().values,
            "unicos": data.nunique(dropna=True).values,
        }
    )
    print(summary.to_string(index=False))
    summary.to_csv(tables_dir / "resumen_columnas.csv", index=False)

    print("\nColumnas con mas valores faltantes:")
    missing = data.isna().sum().sort_values(ascending=False).head(10).reset_index()
    missing.columns = ["columna", "valores_faltantes"]
    print(missing.to_string(index=False))
    missing.to_csv(tables_dir / "valores_faltantes_top.csv", index=False)

    min_date = data["Order_Date"].min()
    max_date = data["Order_Date"].max()
    if pd.isna(min_date) or pd.isna(max_date):
        print("\nRango de fechas: no disponible")
    else:
        print(f"\nRango de fechas: {min_date.date()} a {max_date.date()}")
    print(f"Categorias distintas: {data['Category_Name'].nunique(dropna=True):,}")
    print(f"Materiales distintos: {data['Material'].nunique(dropna=True):,}")

    category_quantity = (
        data.groupby("Category_Name", dropna=False)["Quantity_Sold"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    category_quantity.to_csv(tables_dir / "cantidad_vendida_por_categoria.csv", index=False)
    _save_horizontal_barplot(
        category_quantity,
        "Category_Name",
        "Quantity_Sold",
        "Top categorias por cantidad vendida",
        "Cantidad vendida",
        "Categoria",
        graphs_dir / "cantidad_vendida_por_categoria.png",
    )

    material_quantity = (
        data.groupby("Material", dropna=False)["Quantity_Sold"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    material_quantity.to_csv(tables_dir / "cantidad_vendida_por_material.csv", index=False)
    _save_horizontal_barplot(
        material_quantity,
        "Material",
        "Quantity_Sold",
        "Top materiales por cantidad vendida",
        "Cantidad vendida",
        "Material",
        graphs_dir / "cantidad_vendida_por_material.png",
    )

    category_material_quantity = (
        data.groupby(["Category_Name", "Material"], dropna=False)["Quantity_Sold"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    category_material_quantity["categoria_material"] = (
        category_material_quantity["Category_Name"].fillna("Sin dato").astype(str)
        + " / "
        + category_material_quantity["Material"].fillna("Sin dato").astype(str)
    )
    category_material_quantity.to_csv(
        tables_dir / "cantidad_vendida_por_categoria_material.csv", index=False
    )
    _save_horizontal_barplot(
        category_material_quantity,
        "categoria_material",
        "Quantity_Sold",
        "Top combinaciones categoria-material por demanda",
        "Cantidad vendida",
        "Categoria / material",
        graphs_dir / "cantidad_vendida_por_categoria_material.png",
        top_n=20,
    )

    if "Eco_Certification" in data.columns:
        eco_quantity = (
            data.assign(
                Eco_Certification=lambda frame: frame["Eco_Certification"]
                .fillna("Sin dato")
                .astype(str)
            )
            .groupby("Eco_Certification", dropna=False)["Quantity_Sold"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        eco_quantity.to_csv(
            tables_dir / "demanda_por_certificacion_ecologica.csv", index=False
        )
        _save_horizontal_barplot(
            eco_quantity,
            "Eco_Certification",
            "Quantity_Sold",
            "Demanda por certificacion ecologica",
            "Cantidad vendida",
            "Certificacion ecologica",
            graphs_dir / "demanda_por_certificacion_ecologica.png",
            top_n=12,
        )
    else:
        print("No existe Eco_Certification; se omite el grafico de certificacion ecologica.")

    analytical_demand = (
        data.dropna(subset=["Order_Date", "Category_Name", "Material"])
        .assign(year=lambda frame: frame["Order_Date"].dt.year)
        .assign(month=lambda frame: frame["Order_Date"].dt.month)
        .groupby(["year", "month", "Category_Name", "Material"], dropna=False)[
            "Quantity_Sold"
        ]
        .sum()
        .reset_index(name="total_quantity_sold")
    )
    analytical_demand["log1p_total_quantity_sold"] = np.log1p(
        analytical_demand["total_quantity_sold"].clip(lower=0)
    )
    analytical_demand.to_csv(
        tables_dir / "demanda_escala_original_vs_log.csv", index=False
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(
        analytical_demand["total_quantity_sold"],
        bins=30,
        ax=axes[0],
        color="#4C78A8",
    )
    axes[0].set_title("Demanda agregada en escala original")
    axes[0].set_xlabel("total_quantity_sold")
    axes[0].set_ylabel("Frecuencia")
    axes[0].grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    sns.histplot(
        analytical_demand["log1p_total_quantity_sold"],
        bins=30,
        ax=axes[1],
        color="#F58518",
    )
    axes[1].set_title("Demanda agregada transformada con log1p")
    axes[1].set_xlabel("log1p(total_quantity_sold)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    fig.suptitle("Comparacion de demanda: escala original vs logaritmica", y=1.03)
    plt.tight_layout()
    plt.savefig(
        graphs_dir / "demanda_escala_original_vs_log.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    monthly_demand = (
        data.dropna(subset=["Order_Date"])
        .assign(period=lambda frame: frame["Order_Date"].dt.to_period("M").astype(str))
        .groupby("period", dropna=False)["Quantity_Sold"]
        .sum()
        .reset_index()
    )
    monthly_demand.to_csv(tables_dir / "tendencia_demanda_mensual.csv", index=False)
    plt.figure(figsize=(11, 5))
    sns.lineplot(data=monthly_demand, x="period", y="Quantity_Sold", marker="o")
    plt.title("Tendencia mensual de demanda")
    plt.xlabel("Mes")
    plt.ylabel("Cantidad vendida")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    plt.tight_layout()
    plt.savefig(graphs_dir / "tendencia_demanda_mensual.png", dpi=180)
    plt.close()

    available_sustainability = [column for column in SUSTAINABILITY_COLUMNS if column in data.columns]
    if available_sustainability:
        sustainability = (
            data.groupby("Material", dropna=False)[available_sustainability]
            .mean()
            .reset_index()
        )
        sustainability.to_csv(
            tables_dir / "indicadores_sostenibilidad_por_material.csv", index=False
        )
        sustainability_long = sustainability.melt(
            id_vars="Material",
            var_name="indicador",
            value_name="valor_promedio",
        )
        plt.figure(figsize=(12, 6))
        sns.barplot(
            data=sustainability_long,
            x="Material",
            y="valor_promedio",
            hue="indicador",
        )
        plt.title("Indicadores de sostenibilidad por material")
        plt.xlabel("Material")
        plt.ylabel("Valor promedio")
        plt.xticks(rotation=35, ha="right")
        plt.legend(title="Indicador")
        plt.tight_layout()
        plt.savefig(graphs_dir / "indicadores_sostenibilidad_por_material.png", dpi=150)
        plt.close()
    else:
        print("No hay columnas de sostenibilidad disponibles para graficar por material.")

    print(f"\nGraficos EDA guardados en: {graphs_dir}")
    print(f"Tablas EDA guardadas en: {tables_dir}")
