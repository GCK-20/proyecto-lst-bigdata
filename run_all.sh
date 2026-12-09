#!/usr/bin/env bash
# Ejecuta el pipeline completo desde la raíz del proyecto.
set -e
cd "$(dirname "$0")"
SUBMIT="spark-submit --driver-memory 3g --py-files src/config.py"
echo "== 1/4 Ingesta y almacenamiento ==";  $SUBMIT src/01_ingesta.py
echo "== 2/4 Análisis exploratorio ==";     $SUBMIT src/02_eda.py
echo "== 3/4 Modelo predictivo ==";         $SUBMIT src/03_modelo.py
echo "== 4/4 Visualización y dashboard =="; python3 src/04_visualizacion.py
echo "Listo. Abre dashboard/index.html en el navegador."
