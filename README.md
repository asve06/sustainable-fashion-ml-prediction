# Prediccion de la frecuencia de compra en moda sostenible mediante modelos lineales y no lineales

Proyecto Python para contrastar una Regresion Lineal Multiple contra un XGBoost sobre el dataset `Patagonia_Order.csv` y complementar el modelo ganador con analisis estrategico de materiales sostenibles.

## Objetivo

Analizar la frecuencia/demanda de compra en moda sostenible mediante modelos predictivos de Regresión Lineal Múltiple y XGBoost.

## Estructura

```text
codigo/
  main.py
  smoke_test.py
  requirements.txt
  README.md
  resultados/
    eda/
      graficos/
      tablas/
    modelado_evaluacion/
      graficos/
      tablas/
    validacion_exp_est/
      graficos/
      tablas/
  src/
    data_loader.py
    eda.py
    preprocessing.py
    models.py
    evaluation.py
    strategic_analysis.py
    utils.py
```

## Instalacion

Desde la carpeta `codigo`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecucion

Ejecuta el script desde la carpeta `codigo/`.

```bash
python3 main.py
```

Verificacion rapida del flujo principal sin usar un framework de tests:

```bash
python3 smoke_test.py
```

La ruta esperada es `Patagonia_Order.csv`.

## Flujo de analisis

- Preparacion: EDA inicial, unidad de analisis, definicion de variables, depuracion y construccion del dataset analitico.
- Modelado: agregacion, particion temporal, preprocesamiento y entrenamiento de `LinearRegressionModel` y `XGBoostRegressionModel`.
- Evaluacion: MAE, RMSE y R2 sobre `log1p(total_quantity_sold)`, metricas complementarias en escala original, seleccion del modelo optimo e interpretacion de predictores.
- Validacion experimental: aceptacion observada por material/categoria, oportunidad predicha y clasificacion estrategica.
- Modulo estrategico post-modelo: matriz de aceptacion y oportunidad de materiales sostenibles por grupo etario.

## Organizacion de modelos

`src/models.py` define una clase simple por modelo: `LinearRegressionModel` y `XGBoostRegressionModel`. Cada clase conserva su propio `pipeline`, expone `fit`, `predict`, `interpret` y `get_pipeline`, y reutiliza el mismo preprocesamiento comun para variables numericas y categoricas.

Las metricas principales se calculan sobre `log1p(total_quantity_sold)`. En `comparacion_modelos.csv` tambien se guardan `MAE_original` y `RMSE_original`, que convierten objetivo y predicciones con `expm1` para leer el error aproximado en cantidad vendida. Estas metricas son complementarias y no reemplazan la comparacion principal en escala logaritmica.

## Variables principales

Variable objetivo:

```text
log1p(total_quantity_sold)
```

Predictores usados:

- `year`
- `month`
- `avg_unit_price`
- `order_count`
- `avg_age`
- `return_rate`
- `avg_emissions`
- `avg_water_usage`
- `avg_recycled_percentage`
- `avg_carbon_offset`
- `Category_Name`
- `Material`
- `eco_certification_mode`

## Salidas

Resultados:

- `resultados/eda/`: resumen de columnas, valores faltantes, tablas EDA y graficos descriptivos.
- `resultados/modelado_evaluacion/`: comparacion de modelos, interpretacion de predictores, importancia XGBoost y graficos del modelo optimo.
- `resultados/validacion_exp_est/`: validacion experimental por material/categoria, matriz estrategica por grupo etario, scatter de aceptacion/oportunidad y heatmap de oportunidad.

Graficos principales añadidos o reforzados:

- `demanda_por_certificacion_ecologica.png`: demanda total por `Eco_Certification`.
- `demanda_escala_original_vs_log.png`: contraste visual entre `total_quantity_sold` y `log1p(total_quantity_sold)` para justificar la transformacion logaritmica.
- `cantidad_vendida_por_categoria_material.png`: top de combinaciones categoria-material, mas legible que comparar todas las etiquetas a la vez.
- `validacion_experimental_material_categoria.png`: matriz con cuadrantes por medianas, clasificacion estrategica por color y etiquetas solo en puntos relevantes; el detalle completo queda en CSV.

La matriz del analisis estrategico cruza:

- `AO`: aceptacion observada calculada con ventas normalizadas, feedback normalizado y tasa de devolucion normalizada.
- `OP`: oportunidad predicha promedio, usando predicciones del modelo ganador convertidas con `expm1`.
- Clasificacion: `estrategico`, `emergente`, `estable` o `debil`.
