# Generación reproducible del dataset

## Objetivo

Construir un conjunto de datos sintético, versionado y verificable para entrenar posteriormente modelos que estimen las coordenadas locales `X/Y` del foco. Esta etapa no entrena ni selecciona modelos.

El generador reutiliza exactamente la misma función de pluma sintética y la misma grilla de 48 sensores del simulador MQTT. De esta manera, la validación visual realizada en el dashboard se aplica también a los patrones usados para formar el dataset.

## Unidad de análisis

Cada fila representa un escenario independiente. Para reducir el efecto del ruido de una única lectura, cada variable de sensor es el promedio de varios ciclos simulados bajo el mismo foco y la misma meteorología.

| Grupo | Columnas | Uso posterior |
| --- | --- | --- |
| Identificación | `scenario_id`, `split` | Trazabilidad; no se entregan al modelo |
| Sensores | `pm25_S01_mean` a `pm25_S48_mean` | Variables de entrada |
| Meteorología | velocidad, `sin/cos` del viento, temperatura y humedad | Variables de entrada |
| Diagnóstico | ángulo original del viento e intensidad del foco | Auditoría; excluidas del entrenamiento inicial |
| Objetivos | `source_x_m`, `source_y_m` | Valores que el modelo debe estimar |

La intensidad se conserva para analizar los escenarios, pero se excluye de las variables del primer modelo porque en una aplicación real sería una propiedad desconocida de la fuente. La dirección en grados también se conserva para lectura humana; el modelo utilizará únicamente sus componentes seno y coseno.

## Generación

Desde la raíz del repositorio, primero puede ejecutarse una prueba pequeña:

```bash
docker compose run --rm dataset-builder generate \
  --scenarios 100 \
  --cycles-per-scenario 3 \
  --dataset-version smoke

docker compose run --rm dataset-builder inspect \
  --dataset-version smoke
```

Luego se genera la primera versión experimental:

```bash
docker compose run --rm dataset-builder generate \
  --scenarios 10000 \
  --cycles-per-scenario 3 \
  --dataset-version v001

docker compose run --rm dataset-builder inspect \
  --dataset-version v001
```

Los archivos quedan en `artifacts/datasets/` del equipo anfitrión:

- `air_quality_scenarios_v001.parquet`: formato principal para procesamiento y entrenamiento;
- `air_quality_scenarios_v001.csv`: copia legible e interoperable;
- `air_quality_scenarios_v001_metadata.json`: configuración, roles de columnas, semilla, conteos y hashes SHA-256.

El servicio tiene el perfil `tools`, por lo que no se ejecuta con `docker compose up`. Se inicia únicamente mediante `docker compose run` y finaliza al terminar la generación o inspección.

## Separación de datos

La asignación es determinista y se realiza por escenario antes del entrenamiento:

- 70 % para entrenamiento;
- 15 % para validación;
- 15 % para prueba.

Como cada escenario ocupa una sola fila, sus mediciones promediadas no pueden aparecer en más de una partición. El conjunto de prueba debe mantenerse aislado hasta la evaluación final de los modelos.

## Reproducibilidad y control

La combinación de versión del código, `config/area.json`, semilla, cantidad de escenarios y ciclos determina el contenido sintético. El comando `inspect` comprueba:

- estructura y orden de columnas;
- cantidad de escenarios y particiones;
- identificadores únicos y ausencia de valores faltantes;
- concentraciones no negativas;
- foco dentro del margen espacial configurado;
- integridad de los archivos mediante SHA-256.

El generador no sobrescribe una versión existente salvo que se indique explícitamente `--overwrite`. Para conservar trazabilidad experimental conviene crear una nueva versión cuando cambie la función de simulación, la grilla, el área o cualquier regla de generación.

Los archivos de `artifacts/` están excluidos de Git porque son productos reproducibles y pueden crecer. Al estar montados desde el equipo anfitrión, no se eliminan con `docker compose down -v`.

## Criterio para avanzar al modelado

Una versión queda habilitada para el siguiente hito cuando `inspect` informa `"status": "valid"`, el manifiesto conserva los parámetros usados y no se modificó después la función de simulación. El siguiente paso será construir una línea base de regresión, evaluar la distancia entre foco real y estimado en metros y comparar modelos bajo las mismas particiones.
