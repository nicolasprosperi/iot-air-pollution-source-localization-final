# POC IoT para localización de focos de contaminación atmosférica

El repositorio implementa una prueba de concepto reproducible en Docker Compose donde 48 sensores simulados publican mediciones de PM2.5 por MQTT, un servicio de ingesta las almacena en PostgreSQL/PostGIS y un modelo estima geográficamente la ubicación del foco en el dashboard. También incluye procesos por lotes para generar el dataset, entrenar modelos y conservar los resultados experimentales.

La simulación conserva el foco real como *ground truth*. El dashboard compara esa posición con las estimaciones de todos los modelos persistidos y muestra sus distancias de error en metros.

## Arquitectura implementada

```mermaid
flowchart LR
    S[Simulador de 48 sensores] -->|MQTT QoS 1| M[Mosquitto]
    M --> I[Ingestor Python]
    I --> P[(PostgreSQL y PostGIS)]
    P --> D[API y dashboard de validación]
    S -. misma simulación .-> B[Generador por lotes]
    B --> A[(CSV, Parquet y metadatos)]
    A --> T[Entrenamiento y evaluación]
    T --> R[(Modelo e informes)]
```

El simulador publica un lote de 48 mensajes cada 5 segundos. Cada escenario mantiene un foco y condiciones meteorológicas durante 120 segundos; luego genera otro escenario. Ambos valores pueden modificarse en `.env`.

## Área y grilla

Se utiliza un rectángulo de aproximadamente 8 por 6 km que amplía el área inicial de Villa Crespo, Almagro, Caballito y Parque Chacabuco hacia otros sectores del centro de CABA.

| Límite | Coordenada WGS84 |
| --- | ---: |
| Norte | -34.5905 |
| Sur | -34.6445 |
| Oeste | -58.4830 |
| Este | -58.3955 |

El sistema local usa como origen la esquina sudoeste: `X` crece hacia el este entre 0 y 8000 m, y `Y` crece hacia el norte entre 0 y 6000 m. La grilla tiene ocho columnas separadas aproximadamente 1142,86 m y seis filas separadas 1200 m. Los identificadores avanzan de oeste a este y luego de norte a sur.

| Fila | Sensores | Y local (m) | Latitud |
| ---: | --- | ---: | ---: |
| 1 | S01-S08 | 6000,00 | -34.5905 |
| 2 | S09-S16 | 4800,00 | -34.6013 |
| 3 | S17-S24 | 3600,00 | -34.6121 |
| 4 | S25-S32 | 2400,00 | -34.6229 |
| 5 | S33-S40 | 1200,00 | -34.6337 |
| 6 | S41-S48 | 0,00 | -34.6445 |

| Columna | X local (m) | Longitud |
| ---: | ---: | ---: |
| 1 | 0,00 | -58.4830000 |
| 2 | 1142,86 | -58.4705000 |
| 3 | 2285,71 | -58.4580000 |
| 4 | 3428,57 | -58.4455000 |
| 5 | 4571,43 | -58.4330000 |
| 6 | 5714,29 | -58.4205000 |
| 7 | 6857,14 | -58.4080000 |
| 8 | 8000,00 | -58.3955000 |

La definición autoritativa se encuentra en `config/area.json`. El simulador deriva de ese archivo las coordenadas de todos los sensores. `config/sensors.csv` incluye las 48 coordenadas explícitas para consulta, documentación y futura incorporación a la tesis; una prueba automática controla que coincida con la grilla generada.

Los focos se generan entre el 15 % y el 85 % del ancho y de la altura del rectángulo. Este margen reduce los escenarios donde la pluma abandona inmediatamente el área y facilita la validación visual inicial.

La red original de 20 sensores se utilizó para validar el flujo técnico completo. La grilla de 48 sensores se adopta para la etapa experimental porque aumenta la resolución espacial y mantiene una separación aproximada de 1,1 a 1,2 km entre nodos dentro de un área mayor.

## Ejecución

Requisitos: Docker Engine con el complemento Docker Compose v2.

```bash
cp .env.example .env
docker compose up
```

`docker compose up` construye las imágenes Python y levanta Mosquitto, PostgreSQL/PostGIS, el ingestor, el simulador y el dashboard. En los logs deberían aparecer lotes de 48 publicaciones y mensajes almacenados por el ingestor.

Para ejecutar en segundo plano:

```bash
docker compose up -d
docker compose logs -f sensor-simulator ingestor dashboard
```

El dashboard queda disponible en:

```text
http://localhost:8000
```

### Migración desde la grilla de 20 sensores

La versión 3 modifica el área, las coordenadas de los sensores y las restricciones iniciales de PostgreSQL. Las mediciones producidas por la red anterior no deben mezclarse con la nueva grilla. Después de reemplazar los archivos se debe reiniciar una sola vez el volumen:

```bash
docker compose down -v
docker compose up -d --build
```

Este procedimiento elimina únicamente los datos sintéticos de la ejecución anterior. En las siguientes actualizaciones no se debe usar `-v` salvo que se quiera comenzar otro experimento desde cero.

## Verificación del hito

En otra terminal:

```bash
chmod +x scripts/verify.sh
./scripts/verify.sh
```

El script espera hasta encontrar mediciones y luego comprueba:

- que PostGIS esté activo;
- que existan 48 sensores;
- que se hayan creado escenarios;
- que las mediciones incluyan coordenadas espaciales;
- que el último ciclo contenga los 48 sensores;
- que la API del dashboard responda;
- que el dashboard recupere los 48 sensores del último ciclo.
- que el modelo produzca una estimación después de tres ciclos completos, cuando esté disponible.

Una consulta manual equivalente es:

```bash
docker compose exec postgres psql -U thesis -d air_quality -c "
SELECT sensor_id, pm25_ug_m3, observed_at, ST_AsText(location::geometry)
FROM measurements
ORDER BY measurement_id DESC
LIMIT 48;"
```

## Generación del dataset para Machine Learning

El dataset se graba en disco mediante un servicio independiente. No depende de esperar días de ejecución MQTT: reutiliza la misma función de simulación validada y produce escenarios rápidamente, de manera determinista.

Prueba inicial de 100 escenarios:

```bash
docker compose run --rm dataset-builder generate \
  --scenarios 100 \
  --cycles-per-scenario 3 \
  --dataset-version smoke

docker compose run --rm dataset-builder inspect \
  --dataset-version smoke
```

Primera versión experimental sugerida:

```bash
docker compose run --rm dataset-builder generate \
  --scenarios 10000 \
  --cycles-per-scenario 3 \
  --dataset-version v001

docker compose run --rm dataset-builder inspect \
  --dataset-version v001
```

Cada fila representa un escenario. Contiene el promedio de tres ciclos para cada uno de los 48 sensores, meteorología, campos de diagnóstico y las coordenadas reales `source_x_m` y `source_y_m`. El particionado reproducible es 70 % entrenamiento, 15 % validación y 15 % prueba.

Los resultados se conservan en `artifacts/datasets/` aunque se detengan o eliminen los contenedores:

| Archivo | Finalidad |
| --- | --- |
| `air_quality_scenarios_v001.parquet` | Formato principal para procesamiento y entrenamiento |
| `air_quality_scenarios_v001.csv` | Copia legible e interoperable |
| `air_quality_scenarios_v001_metadata.json` | Parámetros, roles, particiones y hashes SHA-256 |

El generador rechaza sobrescribir una versión existente salvo que se use `--overwrite`. La metodología y las reglas de uso se detallan en `docs/dataset-generation.md`.

## Entrenamiento inicial de modelos

Una vez generado e inspeccionado `v001`:

```bash
docker compose run --rm model-trainer \
  --dataset-version v001 \
  --run-version baseline-v001
```

El proceso compara sobre validación:

- la predicción constante del centro del área;
- regresión lineal normalizada;
- Random Forest;
- Extra Trees.

El ganador se selecciona mediante la menor distancia media. Todos los candidatos se vuelven a entrenar con `train + validation` para permitir la comparación visual, pero solamente el ganador se evalúa una vez sobre `test`. Los resultados se graban en:

```text
artifacts/models/baseline-v001/
artifacts/reports/baseline-v001/
```

El informe incluye distancia media, mediana, percentil 90, RMSE por coordenada y porcentajes dentro de 500 y 1000 metros. También conserva las predicciones, la importancia de variables cuando corresponde y hashes de los artefactos. La metodología completa está en `docs/model-training.md`.

## Inferencia integrada al dashboard

El dashboard carga de forma predeterminada el resultado `baseline-v001`. Para reconstruirlo después de actualizar los archivos:

```bash
docker compose run --rm model-trainer \
  --dataset-version v001 \
  --run-version baseline-v001 \
  --overwrite

docker compose up -d --build dashboard
docker compose logs -f dashboard
```

El reentrenamiento es necesario una vez al migrar desde la versión 6: el experimento anterior conservaba únicamente el ganador, mientras que la comparación visual necesita persistir los cuatro candidatos. El dataset existente se reutiliza y PostgreSQL no se modifica.

La inferencia espera tres ciclos completos del escenario y promedia PM2.5 por sensor, igual que durante la generación del dataset. En un escenario nuevo aparecerá temporalmente `Esperando ciclos`; después de aproximadamente 15 segundos se mostrará la estimación.

La interfaz incorpora:

- marcador rojo para el foco real;
- marcadores diferenciados para Extra Trees, Random Forest, regresión lineal y centro del área;
- selector para mostrar un modelo o todos simultáneamente;
- líneas punteadas entre el foco real y cada estimación;
- tabla comparativa con coordenadas y distancia de error;
- controles independientes para ocultar el foco real y la estimación;
- estado explícito cuando el modelo no está disponible.

Para comprobar la carga del modelo:

```bash
curl -s http://localhost:8000/api/model
```

La configuración puede cambiarse en `.env` mediante `MODEL_RUN_VERSION` e `INFERENCE_CYCLES`. El contrato y las decisiones de implementación se describen en `docs/dashboard-inference.md`.

## Dashboard de validación

El dashboard permite seleccionar cualquiera de los últimos 30 escenarios o seguir automáticamente el escenario más reciente. Para cada escenario muestra el último ciclo completo disponible.

La interfaz incluye:

- los 48 sensores sobre un mapa de OpenStreetMap;
- una escala de color relativa a las concentraciones del ciclo;
- el valor de PM2.5 de cada sensor;
- el foco real utilizado por la simulación;
- el foco estimado por el modelo y su error espacial;
- una flecha con la dirección de transporte de la pluma;
- velocidad y dirección del viento;
- temperatura, humedad e intensidad simulada;
- una tabla con coordenadas geográficas y locales.

El foco real puede ocultarse para observar únicamente las variables que estarán disponibles para el modelo. El mapa utiliza Leaflet y las teselas de OpenStreetMap, por lo que el navegador necesita acceso a Internet para mostrar las calles. La API y los datos continúan ejecutándose localmente.

La escala de colores es relativa al mínimo y máximo de cada ciclo. Se utiliza para revisar el patrón espacial de la simulación y no representa categorías oficiales de calidad del aire.

### API local

El mismo contenedor expone una API mínima:

| Endpoint | Contenido |
| --- | --- |
| `GET /api/health` | Estado de la conexión con PostgreSQL |
| `GET /api/config` | Área, grilla y cantidad esperada de sensores |
| `GET /api/model` | Disponibilidad, versión, modelo seleccionado y modelos cargados |
| `GET /api/scenarios?limit=30` | Lista de escenarios recientes |
| `GET /api/scenarios/latest` | Último ciclo del escenario más reciente |
| `GET /api/scenarios/{scenario_id}` | Último ciclo de un escenario determinado |
| `GET /docs` | Documentación interactiva de FastAPI |

La API se incorpora para desacoplar la visualización de PostgreSQL. El navegador nunca accede directamente a la base de datos.

## Modelo de datos

- `sensors`: posición fija, fila, columna y coordenadas locales de cada nodo.
- `simulation_scenarios`: foco real, intensidad y condiciones meteorológicas de cada escenario.
- `measurements`: PM2.5, meteorología y posición del sensor para cada instante.

Las posiciones se guardan como `geography(Point, 4326)`. También se conservan `x_m` e `y_m`, porque el modelo posterior estimará coordenadas cartesianas dentro del área de estudio.

Las coordenadas del foco se almacenan únicamente en `simulation_scenarios` como variable objetivo. En la etapa de Machine Learning no deben incorporarse a las variables de entrada, porque eso produciría fuga de información (*data leakage*).

La dirección del viento sigue la convención meteorológica: indica desde dónde sopla, en grados desde el norte y en sentido horario. Se almacena el ángulo original y su codificación cíclica:

```text
wind_direction_sin = sin(radianes(dirección))
wind_direction_cos = cos(radianes(dirección))
```

## Mensaje MQTT

Tema: `thesis/air-quality/measurements`

```json
{
  "schema_version": 1,
  "observed_at": "2026-09-17T21:00:00+00:00",
  "sensor": {
    "sensor_id": "S01",
    "grid_row": 1,
    "grid_column": 1,
    "x_m": 0.0,
    "y_m": 6000.0,
    "latitude": -34.5905,
    "longitude": -58.483
  },
  "measurement": {
    "pollutant": "PM2.5",
    "value": 12.4,
    "unit": "ug/m3"
  },
  "weather": {
    "temperature_c": 22.3,
    "humidity_pct": 61.0,
    "wind_speed_m_s": 3.4,
    "wind_direction_deg": 245.0,
    "wind_direction_sin": -0.906308,
    "wind_direction_cos": -0.422618
  },
  "ground_truth": {
    "scenario_id": "0d690853-a65a-4918-a53c-7d4487cb2197",
    "started_at": "2026-09-17T21:00:00+00:00",
    "source_x_m": 3200.0,
    "source_y_m": 2100.0,
    "source_latitude": -34.6211,
    "source_longitude": -58.4371,
    "source_intensity": 140.0
  }
}
```

## Criterio de simulación

El valor de PM2.5 se calcula mediante una pluma sintética simplificada. La concentración aumenta para sensores ubicados a sotavento, disminuye con la distancia longitudinal y transversal, incorpora un fondo urbano, una corrección pequeña por humedad y ruido aleatorio reproducible.

Esta función no pretende reemplazar un modelo atmosférico físico. Su objetivo en la POC es generar patrones espaciales plausibles y controlados para evaluar posteriormente el problema inverso: estimar el foco a partir de las mediciones. El parámetro `SIMULATION_SEED` permite repetir la misma secuencia de condiciones y ruido; los UUID y las marcas de tiempo cambian en cada ejecución.

## Pruebas locales

Las pruebas unitarias de la grilla, la codificación del viento y el núcleo del dataset no necesitan dependencias externas:

```bash
python3 -m unittest discover -s tests -v
```

Para reiniciar completamente la base y repetir el experimento desde cero:

```bash
docker compose down -v
docker compose up
```

El uso de `-v` elimina el volumen local de PostgreSQL y, por lo tanto, todas las mediciones almacenadas.

## Experimentos complementarios de la tesis

Además de la POC Docker, `experiments/` incluye los scripts reconstruidos de evaluación de mínimos cuadrados, perturbaciones gaussianas, entrenamiento multifamilia y confirmación de robustez. **Los archivos de resultados y modelos no están incluidos**: se generan al ejecutar los experimentos.

Consultar **[la guía de reproducción de los experimentos](experiments/README.md)** para instalar dependencias, ejecutar los análisis en el orden correcto y comprender qué resultados se reconstruyen. El punto de partida para una comprobación rápida es:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r experiments/requirements.txt
python experiments/verificar_formula.py
```

El código y los resultados aquí descritos corresponden exclusivamente a simulaciones. No se publican modelos `.joblib` entrenados ni datasets voluminosos y no se han validado sensores reales. Para consultar las tablas y archivos complementarios sin incorporar artefactos grandes al historial Git, utilizar la descarga de la versión indicada a continuación.

### Descarga de evidencias experimentales complementarias (Release v1.0.0)

Los resultados complementarios utilizados para contrastar los métodos de la tesis están disponibles como un archivo adjunto de la **[versión v1.0.0 de GitHub Releases](https://github.com/nicolasprosperi/iot-air-pollution-source-localization-final/releases/tag/v1.0.0)**:

**[Descargar Anexos_Experimentos_Tesis_11Nov2026.zip](https://github.com/nicolasprosperi/iot-air-pollution-source-localization-final/releases/download/v1.0.0/Anexos_Experimentos_Tesis_11Nov2026.zip)** (aprox. 10 MB).

Este archivo contiene tres subpaquetes con scripts, datasets sintéticos reconstruidos y tablas de resultados: validación matemática por mínimos cuadrados, evaluación de generalización con una formulación gaussiana alternativa y entrenamiento multifamilia/robustez. Incluye también el análisis comparativo de Random Forest y Extra Trees. El archivo `LEEME.txt` del paquete identifica cada contenido y las condiciones de uso.

**Alcance de la evidencia:** los datos y artefactos complementarios se reconstruyeron a partir del Anexo A de la tesis; no constituyen mediciones reales ni una validación sobre sensores físicos o sobre el modelo `.joblib` original del equipo Ubuntu. El código de la POC principal se conserva en este repositorio; la guía para reproducir los análisis se encuentra en [`experiments/README.md`](experiments/README.md).

Integridad del paquete (SHA-256):

```text
1433d1325e51aca05e4e11e9dd2b4a1b04252b432a78bb0631424a538538661f
```

**Seguridad de ejecución:** los valores de acceso a PostgreSQL son únicamente para laboratorio. El `docker-compose.yml` original expone los puertos `5432`, `1883` y `8000` en las interfaces del equipo; ejecutar en una red confiable y no abrirlos a Internet sin configurar autenticación, reglas de acceso y contraseñas seguras.

## Estructura del repositorio

```text
.
├── config/
│   ├── area.json
│   └── sensors.csv
├── database/init/001_schema.sql
├── docs/
│   ├── dataset-generation.md
│   ├── dashboard-inference.md
│   ├── model-training.md
│   └── scenario-validation.md
├── artifacts/               # Se genera al ejecutar la POC (ignorado por Git)
│   ├── datasets/
│   ├── models/
│   └── reports/
├── experiments/
│   ├── README.md
│   ├── requirements.txt
│   ├── benchmark_inversion.py
│   ├── prueba_gaussiana.py
│   ├── experimento_multifamilia.py
│   └── entrenar_robusto.py
├── mosquitto/mosquitto.conf
├── scripts/verify.sh
├── services/
│   ├── dataset-builder/
│   ├── dashboard/
│   ├── ingestor/
│   ├── model-trainer/
│   └── sensor-simulator/
├── tests/
│   ├── test_dataset_core.py
│   ├── test_dashboard_static.py
│   ├── test_inference_core.py
│   ├── test_model_metrics.py
│   └── test_simulation.py
├── .env.example
├── docker-compose.yml
└── README.md
```

