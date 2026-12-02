# Validación visual de los escenarios simulados

## Objetivo

Comprobar que la función de simulación produce patrones espaciales coherentes antes de utilizar las mediciones para generar el dataset de Machine Learning. Esta validación no demuestra que la dispersión reproduzca con exactitud un fenómeno atmosférico real; permite detectar errores de dirección, coordenadas, escala o persistencia dentro de la prueba de concepto.

## Procedimiento

1. Levantar los servicios con `docker compose up -d --build`.
2. Abrir `http://localhost:8000`.
3. Mantener activa la opción de seguimiento del escenario más reciente.
4. Observar al menos diez escenarios completos.
5. Revisar escenarios con distintas direcciones y velocidades de viento.
6. Ocultar el foco real y comprobar qué información quedaría disponible para el futuro modelo.
7. Volver a mostrarlo y comparar su posición con el patrón registrado por los sensores.

## Criterios de aceptación

- Cada ciclo contiene exactamente 48 sensores.
- Ninguna concentración de PM2.5 es negativa.
- Los sensores con concentraciones relativamente altas presentan una relación espacial razonable con la dirección de transporte de la pluma.
- Los sensores ubicados a barlovento tienden a registrar valores próximos al nivel de fondo.
- La concentración disminuye al aumentar la separación respecto del eje principal de la pluma.
- Las coordenadas del foco permanecen dentro del rectángulo definido.
- La meteorología y el foco no cambian durante un mismo escenario.
- El cambio de escenario modifica el identificador, el foco y las condiciones meteorológicas.
- El mapa, la tabla y la API muestran los mismos valores para el ciclo seleccionado.

## Registro sugerido

Para cada escenario revisado conviene registrar:

| Campo | Descripción |
| --- | --- |
| Scenario ID | Identificador del escenario |
| Fecha y hora | Momento del último ciclo observado |
| Foco X/Y | Posición real de la fuente |
| Viento | Dirección meteorológica y velocidad |
| PM2.5 mínimo y máximo | Rango observado en los sensores |
| Resultado | Aprobado o requiere revisión |
| Observaciones | Comportamientos inesperados o limitaciones |

## Condición para avanzar

El sistema estará listo para generar el dataset cuando los escenarios revisados cumplan los criterios anteriores o cuando las excepciones observadas puedan explicarse mediante las reglas de la simulación. Cualquier modificación de la función de dispersión debe realizarse antes de congelar el dataset, para evitar mezclar datos producidos con versiones diferentes.
