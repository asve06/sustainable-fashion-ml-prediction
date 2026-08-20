import pandas as pd


def print_phase(title: str) -> None:
    print("\n" + "=" * 72)
    print(title.upper())
    print("=" * 72)


def print_subphase(title: str) -> None:
    print("\n" + "-" * 72)
    print(title)
    print("-" * 72)


def print_summary(title: str, items: dict[str, object]) -> None:
    """Imprime un bloque breve de datos clave para lectura en terminal."""
    print(f"\n{title}")
    for label, value in items.items():
        print(f"  - {label}: {value}")


def print_artifact(path) -> None:
    print(f"  - {path}")


def clean_predictor_name(name: str) -> str:
    return (
        name.replace("numeric__", "")
        .replace("categorical__", "")
        .replace("eco_certification_mode_", "Eco_Certification_Mode_")
    )


def classify_predictor(name: str) -> str:
    clean_name = clean_predictor_name(name)
    if clean_name in {"year", "month"}:
        return "Temporal"
    if any(
        token in clean_name
        for token in [
            "emissions",
            "water_usage",
            "recycled",
            "carbon_offset",
            "Eco_Certification",
            "Material_",
        ]
    ):
        return "Sostenibilidad"
    return "Tradicional"


def select_best_model(comparison: pd.DataFrame) -> tuple[str, str]:
    """Selecciona el modelo con meenor RMSE en escala log."""
    best_row = comparison.iloc[0]
    best_name = best_row["modelo"]
    reason = (
        f"presenta el menor RMSE ({best_row['RMSE']:.4f}) "
        f"y un MAE de {best_row['MAE']:.4f} en la muestra de prueba."
    )
    return best_name, reason
