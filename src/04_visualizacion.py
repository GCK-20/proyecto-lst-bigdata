"""
Paso 4 - Visualización y dashboard.

Lee las predicciones de prueba (Parquet) y las métricas, genera las figuras de
resultados y un dashboard HTML estático en dashboard/index.html.
"""
import os
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def raster(df, col, forma):
    img = np.full(forma, np.nan)
    img[df.fila.values, df["col"].values] = df[col].values
    return img


def main():
    os.makedirs(C.FIGURAS, exist_ok=True)
    img_dir = os.path.join(C.DASHBOARD, "img")
    os.makedirs(img_dir, exist_ok=True)

    pred = pd.read_parquet(C.PREDICCIONES)
    pred["error"] = pred.lst_pred - pred.lst
    forma = (int(pred.fila.max()) + 1, int(pred["col"].max()) + 1)
    metricas = pd.read_csv(os.path.join(C.RESULTADOS, "metricas_modelos.csv"))
    por_mes = pd.read_csv(os.path.join(C.RESULTADOS, "metricas_por_mes_prueba.csv"))
    with open(os.path.join(C.RESULTADOS, "importancia_variables.json")) as f:
        imp = json.load(f)

    # 1. Serie regional real vs. predicha
    fechas = pd.to_datetime(dict(year=por_mes.anio, month=por_mes.mes, day=1))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(fechas, por_mes.lst_real, marker="o", label="LST real")
    ax.plot(fechas, por_mes.lst_pred, marker="s", label="LST predicha")
    ax.set_ylabel("LST promedio regional (°C)")
    ax.set_title("Prueba 2023-2024: temperatura real contra predicha (promedio de la región)")
    ax.grid(alpha=0.3); ax.legend()
    fig.savefig(os.path.join(C.FIGURAS, "res_serie_real_vs_pred.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. RMSE por mes
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar([f"{MESES[m - 1]}\n{a}" for a, m in zip(por_mes.anio, por_mes.mes)], por_mes.rmse,
           color="tab:purple")
    ax.set_ylabel("RMSE (°C)"); ax.set_title("Error por mes en el periodo de prueba")
    ax.tick_params(axis="x", labelsize=7)
    fig.savefig(os.path.join(C.FIGURAS, "res_rmse_por_mes.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. Mapa del error absoluto medio por píxel
    mae_pix = pred.groupby(["fila", "col"]).error.apply(lambda e: e.abs().mean()).reset_index(name="mae")
    fig, ax = plt.subplots(figsize=(6.5, 7))
    im = ax.imshow(raster(mae_pix, "mae", forma), cmap="magma_r")
    fig.colorbar(im, ax=ax, shrink=0.75, label="MAE (°C)")
    ax.set_title("Error absoluto medio por píxel (2023-2024)"); ax.axis("off")
    fig.savefig(os.path.join(C.FIGURAS, "res_mapa_mae.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 4. Dispersión real vs. predicha (muestra)
    m = pred.sample(n=min(60000, len(pred)), random_state=42)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    hb = ax.hexbin(m.lst, m.lst_pred, gridsize=60, cmap="viridis", mincnt=1, bins="log")
    lim = [min(m.lst.min(), m.lst_pred.min()), max(m.lst.max(), m.lst_pred.max())]
    ax.plot(lim, lim, "r--", label="Predicción perfecta")
    fig.colorbar(hb, ax=ax, label="Registros (log)")
    ax.set_xlabel("LST real (°C)"); ax.set_ylabel("LST predicha (°C)")
    ax.set_title("Real contra predicha (muestra de prueba)"); ax.legend()
    fig.savefig(os.path.join(C.FIGURAS, "res_dispersion.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 5. Importancia de variables
    nombres, valores = list(imp["importancia"].keys()), list(imp["importancia"].values())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(nombres[::-1], valores[::-1], color="tab:blue")
    ax.set_title(f"Importancia relativa de variables ({imp['modelo']})")
    ax.set_xlabel("Importancia relativa")
    fig.savefig(os.path.join(C.FIGURAS, "res_importancia.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 6. Comparación de modelos (RMSE)
    val = metricas[metricas.conjunto == "validación"].sort_values("rmse")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colores = ["tab:gray" if n.startswith("Base") else "tab:green" for n in val.modelo]
    ax.barh(val.modelo[::-1], val.rmse[::-1], color=colores[::-1])
    ax.set_xlabel("RMSE en validación 2022 (°C)")
    ax.set_title("Modelos de MLlib (verde) contra líneas base sin aprendizaje (gris)")
    fig.savefig(os.path.join(C.FIGURAS, "res_comparacion_modelos.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 7. Mapas por mes para el dashboard: real | predicha | error
    meses_tabla = []
    for (t, anio, mes), g in pred.groupby(["t", "anio", "mes"]):
        vmin, vmax = np.nanpercentile(g.lst, 1), np.nanpercentile(g.lst, 99)
        fig, ax = plt.subplots(1, 3, figsize=(13, 5))
        for a, col, tit, cmap, lims in [(ax[0], "lst", "Real", "inferno", (vmin, vmax)),
                                        (ax[1], "lst_pred", "Predicha", "inferno", (vmin, vmax)),
                                        (ax[2], "error", "Error (pred - real)", "RdBu_r", (-6, 6))]:
            im = a.imshow(raster(g, col, forma), cmap=cmap, vmin=lims[0], vmax=lims[1])
            a.set_title(tit); a.axis("off"); fig.colorbar(im, ax=a, shrink=0.7, label="°C")
        rmse = float(np.sqrt((g.error ** 2).mean()))
        fig.suptitle(f"{MESES[mes - 1]} {anio} - RMSE {rmse:.2f} °C")
        nombre = f"mapa_{anio}_{mes:02d}.png"
        fig.savefig(os.path.join(img_dir, nombre), dpi=85, bbox_inches="tight")
        plt.close(fig)
        meses_tabla.append({"archivo": f"img/{nombre}", "etiqueta": f"{MESES[mes - 1]} {anio}",
                            "rmse": round(rmse, 2)})

    # Copiar figuras al dashboard
    for f in os.listdir(C.FIGURAS):
        shutil.copy(os.path.join(C.FIGURAS, f), os.path.join(img_dir, f))

    final = metricas[metricas.conjunto == "prueba"].sort_values("rmse")
    filas_html = "".join(
        f"<tr><td>{r.modelo}</td><td>{r.rmse:.3f}</td><td>{r.mae:.3f}</td><td>{r.r2:.3f}</td></tr>"
        for r in final.itertuples())
    mejor = final.iloc[0]
    opciones = "".join(f'<option value="{m["archivo"]}">{m["etiqueta"]} (RMSE {m["rmse"]} °C)</option>'
                       for m in meses_tabla)
    html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dashboard LST Tlaxcala-Puebla</title>
<style>
 body {{font-family: system-ui, sans-serif; margin: 0; background: #f6f6f3; color: #222;}}
 header {{background: #3b2a4a; color: #fff; padding: 18px 24px;}}
 main {{max-width: 1150px; margin: auto; padding: 16px;}}
 .cards {{display: flex; gap: 12px; flex-wrap: wrap;}}
 .card {{background: #fff; border-radius: 10px; padding: 14px 18px; flex: 1; min-width: 160px;
         box-shadow: 0 1px 3px #0002;}}
 .card b {{font-size: 1.6em; display: block;}}
 section {{background: #fff; border-radius: 10px; padding: 16px; margin: 16px 0; box-shadow: 0 1px 3px #0002;}}
 img {{max-width: 100%;}} .grid {{display: grid; grid-template-columns: 1fr 1fr; gap: 12px;}}
 table {{border-collapse: collapse; width: 100%;}} td, th {{border-bottom: 1px solid #ddd; padding: 6px; text-align: left;}}
 select {{font-size: 1em; padding: 6px;}}
 @media (max-width: 700px) {{ .grid {{grid-template-columns: 1fr;}} }}
</style></head><body>
<header><h1>Predicción de temperatura superficial (LST) — Tlaxcala y Puebla</h1>
<p>Pipeline de Big Data con Spark: {len(pred):,} predicciones de prueba (2023–2024) sobre 41,050 píxeles de ~1 km.</p></header>
<main>
<div class="cards">
 <div class="card">Modelo final<b>{mejor.modelo.replace(' (final)', '')}</b></div>
 <div class="card">RMSE prueba<b>{mejor.rmse:.2f} °C</b></div>
 <div class="card">MAE prueba<b>{mejor.mae:.2f} °C</b></div>
 <div class="card">R² prueba<b>{mejor.r2:.3f}</b></div>
</div>
<section><h2>Mapa por mes: real, predicha y error</h2>
<select id="mes" onchange="document.getElementById('mapa').src=this.value">{opciones}</select>
<p><img id="mapa" src="{meses_tabla[0]['archivo']}" alt="Mapas del mes seleccionado"></p></section>
<section><h2>Métricas en prueba (2023–2024)</h2>
<table><tr><th>Modelo</th><th>RMSE (°C)</th><th>MAE (°C)</th><th>R²</th></tr>{filas_html}</table></section>
<section><h2>Resultados</h2><div class="grid">
<img src="img/res_serie_real_vs_pred.png" alt="Serie real vs predicha">
<img src="img/res_rmse_por_mes.png" alt="RMSE por mes">
<img src="img/res_mapa_mae.png" alt="Mapa de error">
<img src="img/res_dispersion.png" alt="Dispersión">
<img src="img/res_comparacion_modelos.png" alt="Comparación de modelos">
<img src="img/res_importancia.png" alt="Importancia de variables">
</div></section>
<section><h2>Análisis exploratorio</h2><div class="grid">
<img src="img/eda_mapas_promedio.png" alt="Mapas promedio">
<img src="img/eda_serie_temporal.png" alt="Serie temporal">
<img src="img/eda_climatologia.png" alt="Climatología">
<img src="img/eda_lst_vs_ndvi.png" alt="LST vs NDVI">
<img src="img/eda_altitud.png" alt="Altitud">
</div></section>
<p style="font-size:.85em;color:#666">Datos: temperatura superficial (LST), NDVI mensual y altitud exportados desde Google Earth Engine ({C.ANIO_INICIO}–{C.ANIO_INICIO + 9}).</p>
</main></body></html>"""
    with open(os.path.join(C.DASHBOARD, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("Figuras en", C.FIGURAS, "| dashboard en", os.path.join(C.DASHBOARD, "index.html"))


if __name__ == "__main__":
    main()
