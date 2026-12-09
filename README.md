# Predicción de temperatura superficial en Tlaxcala y Puebla con Spark

Proyecto final de **Big Data** (IPN UPIIT). Pipeline que ingiere imágenes satelitales mensuales
de Google Earth Engine, las convierte en una tabla de **4.9 millones de registros**
(41,050 píxeles de ~1 km × 120 meses), las almacena en **Parquet + Hive**, entrena modelos de
**Spark MLlib** para predecir la temperatura superficial (LST) del mes siguiente y presenta los
resultados en un **dashboard**.

![Arquitectura](docs/arquitectura.png)

## Datos

| Archivo | Contenido | Tamaño |
|---|---|---|
| `datos/raw/LST_mensual.tif` | Temperatura superficial (°C), 120 bandas mensuales | 14 MB |
| `datos/raw/NDVI_mensual.tif` | Índice de vegetación NDVI, 120 bandas mensuales | 17 MB |
| `datos/raw/ALTITUD.tif` | Altitud (m), 1 banda | 98 KB |

- Región: Tlaxcala y Puebla, rejilla de 261 × 329 píxeles (EPSG:4326, ~0.009° ≈ 1 km); 41,050 píxeles dentro de la región.
- Periodo: 120 meses (banda 0 = enero de `ANIO_INICIO`, configurable en `src/config.py`).
- Origen: exportados desde Google Earth Engine (los archivos ya están incluidos en el repositorio).

## Estructura

```
├── datos/raw/              GeoTIFF de entrada
├── src/
│   ├── config.py           rutas y parámetros
│   ├── 01_ingesta.py       GeoTIFF -> filas (Spark) -> Parquet particionado + tabla Hive
│   ├── 02_eda.py           análisis exploratorio con Spark SQL
│   ├── 03_modelo.py        variables con ventanas + MLlib (lineal, RF, GBT) + evaluación
│   └── 04_visualizacion.py figuras y dashboard HTML
├── resultados/             métricas (CSV/JSON) y figuras
├── dashboard/index.html    dashboard estático
├── docs/arquitectura.png   diagrama de arquitectura
├── run_all.sh              ejecuta todo el pipeline
└── requirements.txt
```

## Cómo ejecutar

### Opción A: Docker (recomendada)

```bash
# 1. Contenedor oficial de Spark 3.5.7 con la carpeta del proyecto montada
docker run -it --name spark-lst -u root \
  -v "$(pwd)":/proyecto -w /proyecto \
  spark:3.5.7-scala2.12-java17-python3-ubuntu bash

# 2. Dentro del contenedor
export PATH=$PATH:/opt/spark/bin
pip3 install numpy pandas pyarrow matplotlib rasterio
./run_all.sh
```

### Opción B: local

Requiere Java 17 y Python 3.10+.

```bash
pip install -r requirements.txt
./run_all.sh
```

El pipeline completo tarda alrededor de 7 minutos en una laptop. Al terminar, abre
`dashboard/index.html` en el navegador.

## Pipeline

1. **Ingesta y procesamiento** (`01_ingesta.py`): Spark lanza 120 tareas, una por mes; cada tarea
   lee su banda con `rasterio` y genera una fila por píxel (coordenadas, mes, LST, NDVI, altitud).
   Los valores `-9999` de Earth Engine y los físicamente imposibles se convierten en `null`.
2. **Almacenamiento**: Parquet particionado por `anio/mes` y tabla de Hive `lst_ndvi_mensual`
   (metastore local) consultable con SQL.
3. **Análisis y modelo** (`02_eda.py`, `03_modelo.py`): EDA con Spark SQL; variables con
   funciones de ventana (rezagos de 1, 2, 3 y 12 meses de LST, rezagos de NDVI, climatología del
   píxel, estacionalidad, altitud y ubicación). Validación temporal: entrenamiento 2016–2021,
   validación 2022 y prueba 2023–2024. Se comparan regresión lineal, Random Forest y GBT contra tres
   líneas base sin aprendizaje.
4. **Visualización** (`04_visualizacion.py`): figuras de EDA y resultados, y dashboard con mapas
   real / predicho / error para cada mes de prueba.

## Resultados principales

| Conjunto | Modelo | RMSE (°C) | MAE (°C) | R² |
|---|---|---|---|---|
| Validación 2022 | Regresión lineal | 1.885 | 1.412 | 0.907 |
| Validación 2022 | GBT | 1.891 | 1.416 | 0.906 |
| Validación 2022 | Random Forest | 1.966 | 1.472 | 0.899 |
| Validación 2022 | Base: climatología del píxel | 2.122 | 1.543 | 0.882 |
| **Prueba 2023–2024** | **Regresión lineal (final)** | **2.629** | **1.960** | **0.824** |
| Prueba 2023–2024 | Base: climatología del píxel | 2.839 | 2.147 | 0.795 |
| Prueba 2023–2024 | Base: persistencia (mes anterior) | 3.598 | 2.800 | 0.671 |

## Autora

Guadalupe Brised Checa Linarte — 6IM1, IPN UPIIT.
