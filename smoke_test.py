from src.data_loader import load_dataset
from src.models import LinearRegressionModel
from src.preprocessing import (
    build_analytical_dataset,
    get_feature_columns,
    temporal_train_test_split,
)


def main() -> None:
    df = load_dataset()
    analytical_df = build_analytical_dataset(df)
    X, y, numeric_features, categorical_features = get_feature_columns(analytical_df)
    X_train, X_test, y_train, _ = temporal_train_test_split(X, y)

    model = LinearRegressionModel(numeric_features, categorical_features)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    if analytical_df.empty or len(predictions) != len(X_test):
        raise RuntimeError("La verificacion rapida no produujo las dimensiones esperadas.")

    print("Smoke test correcto")
    print(f"Dataset analitico: {analytical_df.shape[0]} filas x {analytical_df.shape[1]} columnas")
    print(f"Predicciones generadas: {len(predictions)}")


if __name__ == "__main__":
    main()
