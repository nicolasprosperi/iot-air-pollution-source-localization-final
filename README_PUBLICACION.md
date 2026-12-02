# Publicación del código de la tesis

Este paquete es un **complemento** al proyecto que ya tenés en Ubuntu: conservá las carpetas `services/`, `config/`, `database/`, `mosquitto/`, `scripts/`, `tests/`, `docs/` y el archivo `docker-compose.yml` existentes. El ZIP **no incluye una copia completa de esos archivos**: no están disponibles en esta sesión como árbol de proyecto y no sería responsable inventar sus versiones.

## Contenido agregado

- `.gitignore`: evita subir modelos `.joblib`, datasets, reportes generados, logs y credenciales.
- `experiments/*.py`: scripts del Anexo B para inversión matemática, gaussianas, entrenamiento con diversidad, robustez y comparación RF/ET.
- `experiments/from_appendix/`: código y configuración reconstruidos del Anexo A, usados por los scripts complementarios. **No sustituye** al código principal de `services/`.

**Nota metodológica:** ciertos scripts están preparados para leer archivos de datos generados por pasos previos en su misma carpeta; esos CSV no vienen incluidos. No afirmar que los experimentos se pueden reproducir con un único comando sin documentar la preparación y el orden de ejecución.

## Publicación sin archivos grandes

1. Extraé este ZIP sobre `~/Documents/iot-air-pollution-source-localization`.
2. Conservá todos tus archivos originales locales, incluso los modelos: el `.gitignore` solo los excluye de Git.
3. Como el primer commit ya contiene modelos grandes, **no alcanza con otro commit**. Lo más seguro es crear una carpeta nueva con el código, sin tocar el repositorio actual:

```bash
cd ~/Documents/iot-air-pollution-source-localization
mkdir -p ../tesis-publica
# Copia el código y la configuración sin el historial ni los artefactos pesados.
tar --exclude='./.git' --exclude='./artifacts' -cf - . | (cd ../tesis-publica && tar -xf -)
cd ../tesis-publica
git init -b main
git remote add origin git@github.com:nicolasprosperi/iot-air-pollution-source-localization.git
git add -A
git status --short
git commit -m "Publish thesis source code and reproducible experiment scripts"
git push -u origin main
```

Este método crea una copia independiente y **no borra ni modifica** tu proyecto actual, sus modelos ni su historial. Solo aplica si GitHub sigue vacío después del push rechazado; si ya hay commits remotos, no hagas `push --force`.

**Antes de publicar:** revisá que no haya secretos en los archivos incluidos. `git status --short` muestra los archivos preparados. Confirmá la dirección de GitHub con `git remote -v`.

## Comprobaciones

```bash
git ls-files | grep -E '(\.joblib$|\.parquet$|^artifacts/)' && echo 'REVISAR: hay artefactos en Git'
git ls-files experiments/
git remote -v
```

Si el primer comando no imprime nada, no hay modelos/datasets bajo esas rutas agregados al repositorio. Luego abrí el repositorio público en una ventana privada y verificá que aparezcan las carpetas y archivos relevantes.
