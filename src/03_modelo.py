"""
Paso 3 - Modelo predictivo con Spark MLlib.

Objetivo: predecir la temperatura superficial (LST) de cada píxel en el mes t
usando solo información disponible hasta el mes t-1 (meses anteriores, vegetación,
altitud, ubicación y estacionalidad).

División temporal (sin mezclar el futuro con el pasado):
  - entrenamiento: meses 12..83   (2016-2021)  -> elegir modelo
  - validación:    meses 84..95   (2022)
  - prueba:        meses 96..119  (2023-2024)  -> se evalúa una sola vez
"""
import os
import time
import json
import math
from pyspark.sql import functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import (LinearRegression, RandomForestRegressor,
                                   GBTRegressor)
from pyspark.ml.evaluation import RegressionEvaluator

import config as C

T_VAL = 84          # inicio de validación
FRACCION_ARBOLES = 0.2   # muestra del entrenamiento para los modelos de árboles

FEATURES = ["lst_lag1", "lst_lag2", "lst_lag3", "lst_lag12",
            "ndvi_lag1", "ndvi_lag12", "clim_pixel_mes",
            "altitud", "lat", "lon", "mes_sin", "mes_cos"]


def construir_features(spark):
    d = spark.table(C.TABLA)
    w = Window.partitionBy("pixel_id").orderBy("t")
    d = (d.withColumn("lst_lag1", F.lag("lst", 1).over(w))
          .withColumn("lst_lag2", F.lag("lst", 2).over(w))
          .withColumn("lst_lag3", F.lag("lst", 3).over(w))
          .withColumn("lst_lag12", F.lag("lst", 12).over(w))
          .withColumn("ndvi_lag1", F.lag("ndvi", 1).over(w))
          .withColumn("ndvi_lag12", F.lag("ndvi", 12).over(w))
          .withColumn("mes_sin", F.sin(2 * math.pi * F.col("mes") / 12))
          .withColumn("mes_cos", F.cos(2 * math.pi * F.col("mes") / 12)))
    # Climatología por píxel y mes calculada SOLO con meses anteriores a validación
    # (evita fuga de información del futuro)
    clim = (spark.table(C.TABLA).filter(F.col("t") < T_VAL)
            .groupBy("pixel_id", "mes").agg(F.avg("lst").alias("clim_pixel_mes")))
    d = d.join(clim, ["pixel_id", "mes"], "left")
    return d.dropna(subset=["lst"] + FEATURES)


def metricas(pred, col_pred="prediction"):
    ev = RegressionEvaluator(labelCol="lst", predictionCol=col_pred)
    return {m: ev.setMetricName(m).evaluate(pred) for m in ["rmse", "mae", "r2"]}


def main():
    spark = C.crear_spark("Proyecto LST - 03 Modelo")
    datos = construir_features(spark).cache()
    train = datos.filter((F.col("t") >= 12) & (F.col("t") < T_VAL)).cache()
    val = datos.filter((F.col("t") >= T_VAL) & (F.col("t") < C.T_CORTE)).cache()
    test = datos.filter(F.col("t") >= C.T_CORTE).cache()
    print(f"\nFilas -> entrenamiento: {train.count():,} | validación: {val.count():,} | "
          f"prueba: {test.count():,}")

    # Líneas base (sin aprendizaje)
    filas = []
    for nombre, col in [("Base: persistencia (mes anterior)", "lst_lag1"),
                        ("Base: mismo mes del año anterior", "lst_lag12"),
                        ("Base: climatología del píxel", "clim_pixel_mes")]:
        m = metricas(val, col)
        filas.append({"modelo": nombre, "conjunto": "validación", **m, "tiempo_s": 0.0})
        print(f"{nombre:38s} val  RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.3f}")

    ensamblador = VectorAssembler(inputCols=FEATURES, outputCol="features")
    candidatos = {
        "Regresión lineal": (LinearRegression(featuresCol="features", labelCol="lst"), 1.0),
        "Random Forest": (RandomForestRegressor(featuresCol="features", labelCol="lst",
                                                numTrees=20, maxDepth=10, seed=42), FRACCION_ARBOLES),
        "GBT": (GBTRegressor(featuresCol="features", labelCol="lst",
                             maxIter=40, maxDepth=6, seed=42), FRACCION_ARBOLES),
    }
    modelos = {}
    for nombre, (est, frac) in candidatos.items():
        datos_fit = train if frac == 1.0 else train.sample(fraction=frac, seed=42)
        inicio = time.time()
        modelo = Pipeline(stages=[ensamblador, est]).fit(datos_fit)
        seg = time.time() - inicio
        m = metricas(modelo.transform(val))
        modelos[nombre] = (est, frac)
        filas.append({"modelo": nombre, "conjunto": "validación", **m, "tiempo_s": seg})
        print(f"{nombre:38s} val  RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.3f}  "
              f"({seg:.1f} s, {frac:.0%} del entrenamiento)")

    # Selección por RMSE de validación (solo modelos de MLlib)
    val_ml = [f for f in filas if not f["modelo"].startswith("Base")]
    mejor = min(val_ml, key=lambda f: f["rmse"])["modelo"]
    print(f"\nMejor modelo en validación: {mejor}")

    # Reentrenar el mejor con entrenamiento + validación y evaluar UNA vez en prueba
    est, frac = modelos[mejor]
    train_full = datos.filter((F.col("t") >= 12) & (F.col("t") < C.T_CORTE))
    if frac < 1.0:
        train_full = train_full.sample(fraction=frac, seed=42)
    inicio = time.time()
    modelo_final = Pipeline(stages=[ensamblador, est]).fit(train_full)
    seg = time.time() - inicio
    pred_test = modelo_final.transform(test).cache()
    m_test = metricas(pred_test)
    filas.append({"modelo": mejor + " (final)", "conjunto": "prueba", **m_test, "tiempo_s": seg})
    for nombre, col in [("Base: persistencia (mes anterior)", "lst_lag1"),
                        ("Base: mismo mes del año anterior", "lst_lag12"),
                        ("Base: climatología del píxel", "clim_pixel_mes")]:
        filas.append({"modelo": nombre, "conjunto": "prueba", **metricas(test, col), "tiempo_s": 0.0})
    print(f"Prueba (2023-2024): RMSE={m_test['rmse']:.3f} °C  MAE={m_test['mae']:.3f} °C  "
          f"R2={m_test['r2']:.3f}")

    tabla = spark.createDataFrame(filas)
    print("\nTabla de métricas:")
    tabla.select("conjunto", "modelo", *[F.round(c, 3).alias(c) for c in
                 ["rmse", "mae", "r2", "tiempo_s"]]).orderBy("conjunto", "rmse").show(truncate=False)
    tabla.toPandas().to_csv(os.path.join(C.RESULTADOS, "metricas_modelos.csv"), index=False)

    # Importancia de variables
    final = modelo_final.stages[-1]
    if hasattr(final, "featureImportances"):
        imp = dict(zip(FEATURES, final.featureImportances.toArray().tolist()))
    else:
        # Coeficiente estandarizado: |coef| x desviación estándar de la variable,
        # para que variables con unidades distintas (m, °C, grados) sean comparables
        desv = train_full.select([F.stddev(c).alias(c) for c in FEATURES]).first().asDict()
        imp = {c: abs(b) * desv[c] for c, b in zip(FEATURES, final.coefficients.toArray().tolist())}
        total = sum(imp.values())
        imp = {c: v / total for c, v in imp.items()}
    imp = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True))
    print("Importancia de variables:")
    for k, v in imp.items():
        print(f"  {k:16s} {v:.4f}")
    with open(os.path.join(C.RESULTADOS, "importancia_variables.json"), "w") as f:
        json.dump({"modelo": mejor, "importancia": imp}, f, indent=2)

    # RMSE por mes de prueba
    por_mes = (pred_test.groupBy("t", "anio", "mes")
               .agg(F.sqrt(F.avg((F.col("prediction") - F.col("lst")) ** 2)).alias("rmse"),
                    F.avg("lst").alias("lst_real"), F.avg("prediction").alias("lst_pred"))
               .orderBy("t"))
    por_mes.toPandas().to_csv(os.path.join(C.RESULTADOS, "metricas_por_mes_prueba.csv"), index=False)

    # Guardar modelo y predicciones
    modelo_final.write().overwrite().save(C.MODELO)
    (pred_test.select("pixel_id", "fila", "col", "t", "anio", "mes", "lst",
                      F.col("prediction").alias("lst_pred"))
              .write.mode("overwrite").parquet(C.PREDICCIONES))
    print("Modelo guardado en", C.MODELO, "| predicciones en", C.PREDICCIONES)
    spark.stop()


if __name__ == "__main__":
    main()
