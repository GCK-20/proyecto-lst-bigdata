"""Configuración común del pipeline."""
import os

# Carpeta raíz del proyecto (un nivel arriba de src/)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Datos de entrada (exportados desde Google Earth Engine)
RAW = os.path.join(RAIZ, "datos", "raw")
TIF_LST = os.path.join(RAW, "LST_mensual.tif")     # 120 bandas: temperatura superficial (°C)
TIF_NDVI = os.path.join(RAW, "NDVI_mensual.tif")   # 120 bandas: índice de vegetación
TIF_ALT = os.path.join(RAW, "ALTITUD.tif")         # 1 banda: altitud (m)

# Periodo de las 120 bandas mensuales (banda 0 = enero del año inicial)
ANIO_INICIO = 2015
N_MESES = 120

# Almacenamiento
PARQUET = os.path.join(RAIZ, "datos", "parquet", "lst_ndvi_mensual")
WAREHOUSE = os.path.join(RAIZ, "datos", "warehouse")
TABLA = "lst_ndvi_mensual"

# Resultados
RESULTADOS = os.path.join(RAIZ, "resultados")
FIGURAS = os.path.join(RAIZ, "resultados", "figuras")
MODELO = os.path.join(RAIZ, "resultados", "modelo_lst")
PREDICCIONES = os.path.join(RAIZ, "resultados", "predicciones_test")
DASHBOARD = os.path.join(RAIZ, "dashboard")

# Valor que Earth Engine usa para "sin dato"
NODATA = -9999.0

# División temporal: se entrena con los primeros 8 años y se prueba con los 2 últimos
T_CORTE = 96   # meses 0..95 -> entrenamiento ; 96..119 -> prueba


def crear_spark(nombre):
    """SparkSession con soporte de Hive (metastore local Derby)."""
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .appName(nombre)
             .config("spark.sql.warehouse.dir", WAREHOUSE)
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "24")
             .config("spark.driver.extraJavaOptions",
                     f"-Dderby.system.home={os.path.join(RAIZ, 'datos')} "
                     "-Dio.netty.tryReflectionSetAccessible=true")
             .config("spark.executor.extraJavaOptions",
                     "-Dio.netty.tryReflectionSetAccessible=true")
             .enableHiveSupport()
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark
