# Inferencia del foco en el dashboard

## Objetivo

Completar el circuito de la POC utilizando el modelo seleccionado para estimar la ubicación del foco a partir de mediciones almacenadas en PostgreSQL. La predicción se presenta junto al *ground truth* exclusivamente para evaluar el error del sistema simulado.

## Coherencia con el entrenamiento

Cada fila del dataset `v001` utilizó el promedio de tres ciclos de medición. La inferencia respeta ese contrato:

1. selecciona los tres ciclos completos más recientes del escenario;
2. promedia PM2.5 por cada uno de los 48 sensores;
3. agrega velocidad del viento, componentes seno/coseno, temperatura y humedad;
4. ordena las 53 variables según `report.json`;
5. ejecuta los modelos persistidos del experimento;
6. convierte las coordenadas locales estimadas a WGS84;
7. calcula la distancia euclídea respecto del foco real.

Durante los dos primeros ciclos de un escenario nuevo, la API informa que la predicción está pendiente. No se completa artificialmente un vector parcial ni se mezcla información de escenarios diferentes.

## Ejecución

Los modelos deben existir previamente en:

```text
artifacts/models/baseline-v001/extra_trees.joblib
artifacts/models/baseline-v001/random_forest.joblib
artifacts/models/baseline-v001/linear_regression.joblib
artifacts/models/baseline-v001/area_center.json
artifacts/reports/baseline-v001/report.json
```

Después de actualizar el repositorio:

```bash
docker compose up -d --build dashboard
docker compose logs -f dashboard
```

Estado del modelo:

```bash
curl -s http://localhost:8000/api/model
```

La respuesta esperada contiene `"available": true`, la lista de cuatro modelos, `"selected_model": "extra_trees"` e `"inference_cycles": 3`.

## Representación visual

- rojo: foco real conocido por la simulación;
- violeta: Extra Trees;
- naranja: Random Forest;
- turquesa: regresión lineal;
- gris: baseline del centro del área;
- líneas punteadas: separación de cada estimación respecto del foco real;
- tabla comparativa: coordenadas y error de todos los modelos para el mismo escenario.

El selector permite mostrar todos los modelos o aislar uno. Los controles permiten ocultar independientemente el foco real y las estimaciones. Al ocultar el foco real también desaparecen las líneas de error, reproduciendo mejor la información disponible en una aplicación real.

## Comportamiento ante fallos

El dashboard continúa mostrando sensores y escenarios si los modelos o el informe no existen. En ese caso indica `Modelos no disponibles`. Si falta un archivo individual, carga los restantes. Tampoco intenta inferir cuando no hay tres ciclos completos o falta alguno de los 48 sensores.

## Interpretación metodológica

`Extra Trees` continúa siendo el único modelo seleccionado formalmente mediante el conjunto de validación y el único evaluado sobre prueba. Los demás se vuelven a ajustar con `train + validation` y se guardan para efectuar comparaciones diagnósticas sobre escenarios nuevos. El error instantáneo de un escenario del dashboard no reemplaza las métricas agregadas de validación ni debe utilizarse para volver a seleccionar el modelo.

Al iniciar, también verifica que la cantidad de variables de sensor del modelo coincida con la grilla configurada. Esto impide utilizar accidentalmente el modelo de 48 sensores cuando se experimente con redes de 80 o 108 nodos.

El volumen `artifacts` se monta como sólo lectura dentro del dashboard. El servicio de visualización puede cargar el modelo, pero no modificar los resultados del entrenamiento.

## Limitación metodológica

La distancia respecto del foco real sólo puede calcularse porque la simulación conoce el *ground truth*. En un despliegue real, el sistema mostraría la estimación y su contexto, pero la medición del error requeriría una fuente confirmada mediante inspección u otra evidencia externa.
