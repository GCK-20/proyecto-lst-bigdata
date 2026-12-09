"""
Paso 2 - Análisis exploratorio con Spark SQL sobre la tabla de Hive.

Genera tablas resumen (CSV) y figuras en resultados/figuras/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def guardar_csv(df, nombre):
    df.toPandas().to_csv(os.path.join(C.RESULTADOS, nombre), index=False)


def a_raster(pdf, columna, forma):
    """Reconstruye la imagen (fila, col) a partir de una tabla por píxel."""
    img = np.full(forma, np.nan)
    img[pdf["fila"].values, pdf["col"].values] = pdf[columna].values
    return img


def main():
    os.makedirs(C.FIGURAS, exist_ok=True)
    spark = C.crear_spark("Proyecto LST - 02 EDA")
    spark.table(C.TABLA).createOrReplaceTempView("d")

    # 1. Climatología: promedio por mes del año
    clim = spark.sql("""
        SELECT mes, ROUND(AVG(lst), 2) AS lst_prom, ROUND(AVG(ndvi), 3) AS ndvi_prom,
               ROUND(STDDEV(lst), 2) AS lst_desv
        FROM d GROUP BY mes ORDER BY mes""")
    print("Climatología mensual (toda la región):"); clim.show(12)
    guardar_csv(clim, "eda_climatologia.csv")

    # 2. Serie temporal regional (120 meses)
    serie = spark.sql("""
        SELECT t, anio, mes, AVG(lst) AS lst_prom, AVG(ndvi) AS ndvi_prom
        FROM d GROUP BY t, anio, mes ORDER BY t""").toPandas()
    serie.to_csv(os.path.join(C.RESULTADOS, "eda_serie_mensual.csv"), index=False)

    # 3. Promedio anual
    anual = spark.sql("""
        SELECT anio, ROUND(AVG(lst), 2) AS lst_prom, ROUND(AVG(ndvi), 3) AS ndvi_prom
        FROM d GROUP BY anio ORDER BY anio""")
    print("Promedio anual:"); anual.show()
    guardar_csv(anual, "eda_anual.csv")

    # 4. Relación vegetación - temperatura
    corr = spark.sql("SELECT CORR(lst, ndvi) AS r_lst_ndvi, CORR(lst, altitud) AS r_lst_alt FROM d")
    print("Correlaciones de Pearson:"); corr.show()
    corr_mes = spark.sql("""SELECT mes, ROUND(CORR(lst, ndvi), 3) AS r_lst_ndvi
                            FROM d GROUP BY mes ORDER BY mes""")
    print("Correlación LST-NDVI por mes:"); corr_mes.show(12)
    guardar_csv(corr_mes, "eda_corr_por_mes.csv")

    # 5. Temperatura por franja de altitud (500 m)
    alt = spark.sql("""
        SELECT CAST(FLOOR(altitud / 500) * 500 AS INT) AS franja_m,
               COUNT(DISTINCT pixel_id) AS pixeles,
               ROUND(AVG(lst), 2) AS lst_prom, ROUND(AVG(ndvi), 3) AS ndvi_prom
        FROM d GROUP BY 1 ORDER BY 1""")
    print("Por franja de altitud:"); alt.show(20)
    guardar_csv(alt, "eda_altitud.csv")
    alt_pd = alt.toPandas()

    # 6. Promedio por píxel (para mapas)
    pix = spark.sql("""
        SELECT pixel_id, fila, col, AVG(lst) AS lst_prom, AVG(ndvi) AS ndvi_prom,
               FIRST(altitud) AS altitud
        FROM d GROUP BY pixel_id, fila, col""").toPandas()
    alto, ancho = int(pix.fila.max()) + 1, int(pix["col"].max()) + 1

    # Muestra para el diagrama de dispersión
    muestra = spark.sql("SELECT lst, ndvi FROM d WHERE lst IS NOT NULL AND ndvi IS NOT NULL") \
        .sample(fraction=0.03, seed=42).toPandas()
    spark.stop()

    # ---------------- Figuras ----------------
    clim_pd = pd.read_csv(os.path.join(C.RESULTADOS, "eda_climatologia.csv"))

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for a, col, titulo, cmap in [(ax[0], "lst_prom", "LST promedio (°C)", "inferno"),
                                 (ax[1], "ndvi_prom", "NDVI promedio", "YlGn"),
                                 (ax[2], "altitud", "Altitud (m)", "terrain")]:
        im = a.imshow(a_raster(pix, col, (alto, ancho)), cmap=cmap)
        a.set_title(titulo); a.axis("off"); fig.colorbar(im, ax=a, shrink=0.75)
    fig.suptitle(f"Promedios {C.ANIO_INICIO}–{C.ANIO_INICIO + 9} por píxel (Tlaxcala y Puebla)")
    fig.savefig(os.path.join(C.FIGURAS, "eda_mapas_promedio.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fechas = pd.to_datetime(dict(year=serie.anio, month=serie.mes, day=1))
    fig, ax1 = plt.subplots(figsize=(12, 4.5))
    ax1.plot(fechas, serie.lst_prom, color="tab:red", label="LST promedio (°C)")
    ax1.set_ylabel("LST (°C)", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(fechas, serie.ndvi_prom, color="tab:green", label="NDVI promedio")
    ax2.set_ylabel("NDVI", color="tab:green")
    ax1.set_title("Serie mensual regional de temperatura superficial y vegetación")
    ax1.grid(alpha=0.3)
    fig.savefig(os.path.join(C.FIGURAS, "eda_serie_temporal.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.bar(MESES, clim_pd.lst_prom, color="tab:orange", label="LST (°C)")
    ax1.set_ylabel("LST promedio (°C)")
    ax2 = ax1.twinx()
    ax2.plot(MESES, clim_pd.ndvi_prom, color="tab:green", marker="o", label="NDVI")
    ax2.set_ylabel("NDVI promedio")
    ax1.set_title("Climatología: la temperatura sube antes de las lluvias y baja cuando reverdece")
    fig.savefig(os.path.join(C.FIGURAS, "eda_climatologia.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    hb = ax.hexbin(muestra.ndvi, muestra.lst, gridsize=60, cmap="viridis", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="Número de registros (log)")
    ax.set_xlabel("NDVI"); ax.set_ylabel("LST (°C)")
    ax.set_title("A más vegetación, menor temperatura superficial (muestra del 3 %)")
    fig.savefig(os.path.join(C.FIGURAS, "eda_lst_vs_ndvi.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(alt_pd.franja_m.astype(str), alt_pd.lst_prom, color="tab:brown")
    ax.set_xlabel("Franja de altitud (m, inicio)"); ax.set_ylabel("LST promedio (°C)")
    ax.set_title("La temperatura superficial disminuye con la altitud")
    plt.xticks(rotation=45)
    fig.savefig(os.path.join(C.FIGURAS, "eda_altitud.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("Figuras del EDA guardadas en", C.FIGURAS)


if __name__ == "__main__":
    main()
