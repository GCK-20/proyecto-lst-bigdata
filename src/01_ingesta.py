"""
Paso 1 - Ingesta y procesamiento inicial.

Lee los GeoTIFF mensuales de Google Earth Engine (LST, NDVI y altitud) y convierte
cada píxel de cada mes en una fila. La lectura se distribuye: cada tarea de Spark
lee una banda (un mes) con rasterio.

Salida: Parquet particionado por año y mes + tabla de Hive `lst_ndvi_mensual`.
"""
import time
import numpy as np
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, IntegerType,
                               DoubleType, FloatType)

import config as C

ESQUEMA = StructType([
    StructField("pixel_id", IntegerType(), False),
    StructField("fila", IntegerType(), False),
    StructField("col", IntegerType(), False),
    StructField("lon", DoubleType(), False),
    StructField("lat", DoubleType(), False),
    StructField("t", IntegerType(), False),          # índice del mes (0..119)
    StructField("anio", IntegerType(), False),
    StructField("mes", IntegerType(), False),
    StructField("lst", FloatType(), True),           # °C
    StructField("ndvi", FloatType(), True),
    StructField("altitud", FloatType(), True),       # m
])


def leer_banda(t, tif_alt, tif_lst, tif_ndvi, anio_inicio):
    """Se ejecuta en cada tarea de Spark: lee el mes t de los GeoTIFF y devuelve una fila por píxel."""
    import rasterio
    with rasterio.open(tif_alt) as r:
        alt = r.read(1)
        transform = r.transform
    filas, cols = np.nonzero(~np.isnan(alt))                 # píxeles dentro de la región
    xs, ys = rasterio.transform.xy(transform, filas, cols)   # centro de cada píxel
    with rasterio.open(tif_lst) as rl, rasterio.open(tif_ndvi) as rn:
        lst = rl.read(t + 1)[filas, cols]
        ndvi = rn.read(t + 1)[filas, cols]
    anio, mes = anio_inicio + t // 12, t % 12 + 1
    ancho = alt.shape[1]
    for f, c, x, y, l, n in zip(filas.tolist(), cols.tolist(), list(xs), list(ys),
                                lst.tolist(), ndvi.tolist()):
        yield (f * ancho + c, f, c, float(x), float(y), t, anio, mes,
               float(l), float(n), float(alt[f, c]))


def main():
    spark = C.crear_spark("Proyecto LST - 01 Ingesta")
    inicio = time.time()

    # Cada mes (banda) se lee en una tarea distinta: 120 tareas en paralelo
    meses = spark.sparkContext.parallelize(range(C.N_MESES), C.N_MESES)
    # Las rutas se calculan en el driver y viajan a las tareas dentro de la función
    rutas = (C.TIF_ALT, C.TIF_LST, C.TIF_NDVI, C.ANIO_INICIO)
    filas = meses.flatMap(lambda t: leer_banda(t, *rutas))
    crudo = spark.createDataFrame(filas, schema=ESQUEMA)

    # Limpieza: el valor -9999 de Earth Engine y valores físicamente imposibles -> null
    limpio = (crudo
              .withColumn("lst", F.when((F.col("lst") == C.NODATA) |
                                        (F.col("lst") < -30) | (F.col("lst") > 70), None)
                          .otherwise(F.col("lst")))
              .withColumn("ndvi", F.when((F.col("ndvi") == C.NODATA) |
                                         (F.col("ndvi") < -1) | (F.col("ndvi") > 1), None)
                          .otherwise(F.col("ndvi"))))

    (limpio.write.mode("overwrite")
           .partitionBy("anio", "mes")
           .parquet(C.PARQUET))
    print(f"\nParquet escrito en {C.PARQUET} en {time.time() - inicio:.1f} s")

    # Tabla de Hive sobre el Parquet (consultable con SQL)
    spark.sql(f"DROP TABLE IF EXISTS {C.TABLA}")
    spark.sql(f"CREATE TABLE {C.TABLA} USING PARQUET LOCATION '{C.PARQUET}'")
    spark.sql(f"MSCK REPAIR TABLE {C.TABLA}")

    df = spark.table(C.TABLA)
    total = df.count()
    print(f"Filas en la tabla {C.TABLA}: {total:,}")
    print(f"Píxeles por mes: {df.select('pixel_id').distinct().count():,} | "
          f"Meses: {df.select('t').distinct().count()} | "
          f"Particiones (año, mes): {df.select('anio', 'mes').distinct().count()}")
    df.printSchema()
    print("Valores nulos tras la limpieza:")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
               for c in ["lst", "ndvi", "altitud"]]).show()
    print("Resumen estadístico:")
    df.select("lst", "ndvi", "altitud").summary("count", "min", "mean", "max").show()
    df.show(5)
    spark.stop()


if __name__ == "__main__":
    main()
