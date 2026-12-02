# Entrenamiento y evaluación inicial de modelos

## Objetivo

Comparar modelos de regresión capaces de estimar `source_x_m` y `source_y_m` a partir de las 48 mediciones de PM2.5 y las variables meteorológicas permitidas. La métrica principal es la distancia euclídea, expresada en metros, entre el foco real y el estimado.

## Modelos incluidos

| Modelo | Propósito |
| --- | --- |
| Centro del área | Referencia ingenua que no utiliza las mediciones |
| Regresión lineal | Línea base estadística interpretable |
| Random Forest | Modelo no lineal basado en conjuntos de árboles |
| Extra Trees | Variante de árboles con mayor aleatorización |

La intensidad del foco, el ángulo original del viento, los identificadores y las coordenadas reales quedan excluidos de las variables de entrada. La dirección del viento se incorpora únicamente como seno y coseno.

## Política de particiones

Los modelos se ajustan con `train` y se comparan exclusivamente sobre `validation`. Después de seleccionar el menor error medio, todos se vuelven a ajustar con `train + validation` para habilitar comparaciones posteriores sobre escenarios nuevos. Solamente el ganador se evalúa una vez sobre `test`. Esto evita elegir el modelo observando repetidamente el conjunto de prueba.

## Ejecución

Con el dataset `v001` ya generado y validado:

```bash
docker compose run --rm model-trainer \
  --dataset-version v001 \
  --run-version baseline-v001
```

Para repetir deliberadamente el mismo identificador se debe agregar `--overwrite`. Durante el trabajo experimental es preferible utilizar una nueva versión de ejecución.

## Resultados almacenados

En `artifacts/models/baseline-v001/` se guardan los cuatro modelos reentrenados con `train + validation`, además del alias `best_model` conservado por compatibilidad. En `artifacts/reports/baseline-v001/` se generan:

- `report.md`: resumen legible y tabla comparativa;
- `report.json`: parámetros, métricas y trazabilidad;
- `metrics.csv`: métricas listas para análisis;
- `validation_predictions.csv`: predicciones de todos los candidatos sobre validación;
- `test_predictions.csv`: predicciones finales del modelo seleccionado;
- `feature_importance_extra_trees.csv` y `feature_importance_random_forest.csv`: importancia de variables de los modelos de árboles;
- `manifest.json`: tamaño y SHA-256 de los artefactos.

Los archivos `.joblib` de los tres regresores y `area_center.json` quedan en el directorio de modelos. Persistirlos permite comparar sus estimaciones en el dashboard sin modificar la política de selección: las métricas de prueba siguen correspondiendo únicamente al ganador.

## Métricas

- distancia media en metros, utilizada para seleccionar el modelo;
- mediana y percentil 90 de la distancia;
- RMSE independiente para X e Y;
- porcentaje de estimaciones dentro de 500 m y de 1000 m.

La media resume el rendimiento global, mientras que la mediana y el percentil 90 permiten observar el comportamiento típico y los errores más altos. Los umbrales de 500 y 1000 m facilitan una interpretación operativa dentro del área de 8 por 6 km.

Estas métricas corresponden a datos sintéticos producidos por el mismo modelo de dispersión utilizado para construir el entrenamiento. Por lo tanto, permiten comparar algoritmos dentro de la POC, pero no prueban todavía generalización sobre mediciones ambientales reales.
