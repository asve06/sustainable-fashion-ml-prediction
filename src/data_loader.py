from pathlib import Path

import pandas as pd


DATASET_NAME = "Patagonia_Order.csv"


def find_dataset_path(dataset_name: str = DATASET_NAME) -> Path:
    """Busca el archivo de datos desde las rutas usuales del proyecto."""
    current_dir = Path.cwd()
    file_dir = Path(__file__).resolve().parents[2]

    candidates = [
        current_dir / ".." / dataset_name,
        current_dir / dataset_name,
        file_dir / dataset_name,
        file_dir.parent / dataset_name,
    ]

    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.exists():
            return candidate


    searched = "\n".join(str(path.resolve()) for path in candidates)
    raise FileNotFoundError(
        f"No se encontro el dataset '{dataset_name}'. Rutas revisadas:\n{searched}"
    )


def load_dataset() -> pd.DataFrame:
    """Carga el dataset transaccional original."""
    dataset_path = find_dataset_path()
    df = pd.read_csv(dataset_path)
    return df
