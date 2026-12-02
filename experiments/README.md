# Reproducción de los experimentos complementarios

Esta carpeta contiene las implementaciones de análisis que complementan la POC principal. El experimento inicial (dataset `v001` y modelos del dashboard) se ejecuta con Docker Compose, según el README de la raíz. Los experimentos de aquí utilizan Python de forma local.

**Alcance:** todos los datos son sintéticos. Las pruebas de inversión y generalización no constituyen una validación con sensores físicos ni una garantía de precisión en CABA. Los artefactos experimentales se **reconstruyen con el código** incluido en `from_appendix/` y no corresponden a los modelos `.joblib` originales retirados del repositorio por su tamaño. Por eso, al reportar métricas, debe distinguirse entre resultados originalmente registrados y resultados obtenidos al volver a ejecutar estos scripts.

## Preparar el entorno

La tesis documenta para los análisis complementarios **Python 3.13.5** y las versiones detalladas en `requirements.txt`. Se recomienda utilizar esa versión para aproximarse a los resultados reportados. Desde la raíz del repositorio, con Python 3.13 disponible:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r experiments/requirements.txt
```

Las versiones siguen las declaradas en la sección 5.13 de la tesis para el entorno complementario; `matplotlib` se incluye para los gráficos. Es recomendable registrar la versión de Python, las bibliotecas y el commit usado. No se ha ejecutado toda la secuencia de experimentos nuevamente durante esta revisión.

## Verificación rápida

```bash
python experiments/verificar_formula.py
python experiments/benchmark_inversion.py --n-scenarios 100 --limit 3 --no-ml
```

La segunda orden es una prueba de funcionamiento, **no** una reproducción de las métricas de la tesis. Escribe archivos en `experiments/`, excluidos del repositorio por `.gitignore`.

## Secuencia para reproducir el análisis completo

Ejecutar desde la **raíz del repositorio** y respetar el orden. La ejecución completa puede requerir bastante CPU, memoria y tiempo.

**1. Reconstruir dataset, Extra Trees e inversión de mínimos cuadrados (escenarios originales):**

```bash
python experiments/benchmark_inversion.py --n-scenarios 10000
python experiments/analizar_resultados.py
python experiments/validacion_rf_et.py
```

El benchmark genera `experiments/dataset_reconstruido.csv`, `experiments/comparacion_por_escenario.csv` y `experiments/resumen_resultados.json`. El análisis añade intervalos de confianza y gráficos.

**2. Pruebas de generalización ante pluma gaussiana:**

```bash
python experiments/prueba_gaussiana.py
python experiments/analizar_y_graficar.py
python experiments/control_oraculo_200.py
```

`prueba_gaussiana.py` reutiliza `comparacion_por_escenario.csv` del primer paso. `control_oraculo_200.py` es un control diagnóstico que conoce la ecuación gaussiana real; **no representa una comparación justa con los modelos que desconocen esa ecuación**.

**3. Entrenamiento multifamilia y pruebas externas:**

```bash
python experiments/experimento_multifamilia.py
```

Este script reconstruye y compara un modelo Extra Trees entrenado con datos originales frente a otro entrenado con patrones originales y gaussianos.

**4. Entrenamiento robusto y conjunto confirmatorio nuevo:**

```bash
python experiments/entrenar_robusto.py
python experiments/evaluar_robustez_por_modelo.py --model original
python experiments/evaluar_robustez_por_modelo.py --model gaussianas
python experiments/evaluar_robustez_por_modelo.py --model robusto
python experiments/analizar_confirmacion.py
```

Las predicciones se ejecutan por modelo para limitar el consumo simultáneo de memoria. También existe `experimento_robustez.py`, que implementa la segunda iteración en un solo programa; no es necesario ejecutarlo además del flujo de cinco órdenes anterior.

## Qué se publica y qué se regenera

- Se publica: código Python, configuraciones del área y los sensores, documentación y pruebas.
- No se publica directamente en Git: `*.joblib`, CSV de predicciones, gráficos, informes JSON ni datasets generados; están excluidos por `.gitignore`. Para respaldar las tablas y predicciones citadas en la tesis, descargar `Anexos_Experimentos_Tesis_11Nov2026.zip` desde la [Release v1.0.0](https://github.com/nicolasprosperi/iot-air-pollution-source-localization-final/releases/tag/v1.0.0), según el enlace incluido en el README principal.
- Los scripts guardan esos resultados en esta misma carpeta. No conviene borrar los resultados hasta terminar de contrastarlos con las tablas de la tesis.

## Interpretación de resultados

El benchmark inverso que conoce la ecuación sintética original resuelve un problema más favorable que la localización ambiental real. Las pruebas gaussianas, de viento variable y sesgo de sensores examinan cambios en el generador, no despliegues reales. Las métricas finales deben citar el número de escenarios y las condiciones del conjunto de prueba; no extrapolarse a otras ciudades, fenómenos atmosféricos o configuraciones de sensores.
