from src.data_loader import load_dataset
from src.eda import ensure_results_dirs, run_initial_eda
from src.evaluation import evaluate_model, print_metrics
from src.models import (
    LinearRegressionModel,
    XGBoostRegressionModel,
    interpret_model,
    save_interpretation_plot,
    save_signed_coefficients_plot,
)
from src.preprocessing import (
    build_analytical_dataset,
    get_feature_columns,
    temporal_train_test_split,
)
from src.strategic_analysis import (
    run_age_group_strategic_matrix,
    run_experimental_validation,
)
from src.utils import (
    classify_predictor,
    clean_predictor_name,
    print_artifact,
    print_phase,
    print_subphase,
    print_summary,
    select_best_model,
)


def main():
    result_dirs = ensure_results_dirs()
    eda_graphs_dir, eda_tables_dir = result_dirs["eda"]
    modeling_graphs_dir, modeling_tables_dir = result_dirs["modeling"]
    validation_graphs_dir, validation_tables_dir = result_dirs["validation"]
    strategic_graphs_dir, strategic_tables_dir = result_dirs["strategic"]

    print_phase("Fase I Preparación")
    print_subphase("Subfase I: Unidad de análisis y definición de variables")
    df = load_dataset()
    run_initial_eda(df, eda_graphs_dir, eda_tables_dir)

    print_summary(
        "Diseño analítico",
        {
            "Unidad transaccional": "orden de compra individual",
            "Unidad modelada": "año, mes, categoría y material",
            "Variable objetivo": "log1p(total_quantity_sold)",
            "Predictores": "temporales, precio, edad promedio, devoluciones, sostenibilidad, categoría y material",
            "Control de fuga": "Total_Revenue ($) se excluye como predictor",
        },
    )

    print_subphase("Subfase II: Depuración del histórico y construcción del dataset analítico")
    analytical_df = build_analytical_dataset(df)

    print_summary(
        "Dataset de modelado",
        {
            "Registros transaccionales": f"{len(df):,}",
            "Filas agregadas": f"{len(analytical_df):,}",
            "Columnas agregadas": f"{analytical_df.shape[1]:,}",
            "Nivel de agregación": "año, mes, categoría y material",
        },
    )

    print_phase("Fase II Modelado")
    print_subphase("Subfase III: Agregación, partición temporal y preprocesamiento")
    X, y, numeric_features, categorical_features = get_feature_columns(analytical_df)
    X_train, X_test, y_train, y_test = temporal_train_test_split(X, y)

    print_summary(
        "Partición temporal",
        {
            "Entrenamiento": f"{len(X_train):,} filas iniciales",
            "Prueba": f"{len(X_test):,} filas finales",
            "Criterio": "80/20 conservando el orden temporal",
        },
    )

    print_subphase("Subfase IV: Entrenamiento de Regresión Lineal Múltiple y XGBoost")
    models = [
        LinearRegressionModel(numeric_features, categorical_features),
        XGBoostRegressionModel(numeric_features, categorical_features),
    ]

    results = []
    fitted_models = {}

    for model in models:
        print(f"Entrenando: {model.name}")
        model.fit(X_train, y_train)
        fitted_models[model.name] = model
        results.append(evaluate_model(model.name, model, X_test, y_test))

    print_phase("Fase III Evaluación")
    print_subphase("Subfase V: Evaluación predictiva con MAE, RMSE y R²")
    comparison = print_metrics(results)
    comparison_path = modeling_tables_dir / "comparacion_modelos.csv"
    comparison.to_csv(comparison_path, index=False)
    best_name, best_reason = select_best_model(comparison)
    best_model = fitted_models[best_name]

    print_summary("Modelo seleccionado", {"Modelo": best_name, "Razón": best_reason})

    print_subphase("Subfase VI: Análisis del modelo óptimo e interpretación de predictores")
    interpretation = interpret_model(best_model, top_n=10)
    if interpretation.empty:
        print("No fue posible extraer importancias para este modelo.")
    else:
        interpretation["predictor_limpio"] = interpretation["predictor"].map(clean_predictor_name)
        interpretation["tipo_variable"] = interpretation["predictor"].map(classify_predictor)
        print("Top 10 predictores del modelo óptimo:")
        print(interpretation.to_string(index=False))
        interpretation_path = modeling_tables_dir / "interpretacion_predictores_modelo_optimo.csv"
        interpretation.to_csv(interpretation_path, index=False)
        value_column = "coeficiente_abs" if "coeficiente_abs" in interpretation.columns else "importancia"
        save_interpretation_plot(
            interpretation,
            value_column,
            f"Predictores principales del modelo óptimo: {best_name}",
            modeling_graphs_dir / "predictores_modelo_optimo.png",
        )
        if "coeficiente_abs" in interpretation.columns:
            save_signed_coefficients_plot(
                interpretation,
                f"Coeficientes con signo del modelo óptimo: {best_name}",
                modeling_graphs_dir / "coeficientes_con_signo_modelo_optimo.png",
            )

    xgb_interpretation = interpret_model(fitted_models["XGBoost Regressor"], top_n=15)
    if not xgb_interpretation.empty:
        xgb_interpretation["predictor_limpio"] = xgb_interpretation["predictor"].map(clean_predictor_name)
        xgb_interpretation["tipo_variable"] = xgb_interpretation["predictor"].map(classify_predictor)
        xgb_path = modeling_tables_dir / "importancia_xgboost.csv"
        xgb_interpretation.to_csv(xgb_path, index=False)
        save_interpretation_plot(
            xgb_interpretation,
            "importancia",
            "Importancia de predictores en XGBoost",
            modeling_graphs_dir / "importancia_xgboost.png",
            top_n=15,
        )
        print("\nTop 15 importancias XGBoost guardadas para validación documental:")
        print(xgb_interpretation.to_string(index=False))

    print_phase("Fase IV Validación Experimental")
    print_subphase("Subfase VII: Índice de aceptación observada por material y categoría")
    print_subphase("Subfase VIII: Estimación de oportunidad predicha y clasificación estratégica")
    validation = run_experimental_validation(
        df,
        analytical_df,
        X,
        best_model,
        validation_graphs_dir,
        validation_tables_dir,
    )
    print("Top 10 oportunidades predichas por material y categoría:")
    print(validation.head(10).to_string(index=False))

    print_phase("Módulo estratégico post-modelo: Matriz de aceptación y oportunidad por grupo etario")
    print("Este módulo no reemplaza la validación experimental: usa el modelo ganador como insumo estratégico post-modelo.")
    age_matrix = run_age_group_strategic_matrix(
        df,
        best_model,
        strategic_graphs_dir,
        strategic_tables_dir,
    )
    print("Top 10 combinaciones material/grupo etario por oportunidad predicha:")
    print(age_matrix.head(10).to_string(index=False))
    print_phase("Resumen de salidas")
    print("Tablas principales:")
    print_artifact(comparison_path)
    if not interpretation.empty:
        print_artifact(interpretation_path)
    print_artifact(validation_tables_dir / "validacion_experimental_material_categoria.csv")
    print_artifact(strategic_tables_dir / "matriz_aceptacion_oportunidad_grupo_etario.csv")
    print_artifact(modeling_tables_dir / "importancia_xgboost.csv")
    print("Gráficos principales:")
    print_artifact(validation_graphs_dir / "validacion_experimental_material_categoria.png")
    print_artifact(strategic_graphs_dir / "matriz_aceptacion_oportunidad_grupo_etario.png")
    print_artifact(strategic_graphs_dir / "heatmap_oportunidad_grupo_etario.png")
    print_artifact(modeling_graphs_dir / "importancia_xgboost.png")
    print_artifact(modeling_graphs_dir / "predictores_modelo_optimo.png")
    print_artifact(modeling_graphs_dir / "coeficientes_con_signo_modelo_optimo.png")


if __name__ == "__main__":
    main()
