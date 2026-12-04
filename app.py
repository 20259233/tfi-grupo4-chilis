"""Planificador de pre-ensamble de proteínas · Chili's (Delosi) · TFI Grupo 4.

Usuario: gerente de tienda, cada lunes antes de las 8:00 a. m.
Decisión: cuántas unidades de cada proteína pre-ensamblar por día.
Regla de negocio: recomendación = pronóstico del modelo × factor de la proteína (percentil elegido),
redondeado hacia arriba a unidades completas (medias porciones en Chicken 5 oz).
"""
import json
import math
import os
import time
from datetime import datetime

import gradio as gr
import mlflow.pyfunc
import numpy as np
import pandas as pd

# --- Modelo y configuración ---------------------------------------------------------------
MODELO = mlflow.pyfunc.load_model("modelo")
CONFIG = json.load(open("config_app.json", encoding="utf-8"))
CAMPOS = CONFIG["campos"]
COLUMNAS = [c["columna"] for c in CAMPOS]
NUMERICAS = [c["columna"] for c in CAMPOS if c["tipo"] == "numero"]
REGLA = CONFIG["regla_negocio"]
FACTOR = REGLA["factor_por_proteina"]
COSTO = REGLA["costo_porcion"]
RES_INF, RES_SUP = REGLA["residuo_inferior"], REGLA["residuo_superior"]
INTERVALO = REGLA.get("intervalo_relativo_por_proteina", {})   # [P10, P90] de real / estimado
REGISTRO = "inferencias.csv"
MEDIA_PORCION = {"CHICKEN 5 OZ (PORCION)"}


def redondear(valor, proteina):
    """Unidades completas hacia arriba; medias porciones donde la receta las admite."""
    if proteina in MEDIA_PORCION:
        return math.ceil(valor * 2) / 2
    return float(math.ceil(valor - 1e-9))


def a_dataframe(valores):
    """Arma la fila con las columnas exactas de la firma: numéricas como float, categóricas como str."""
    fila = {}
    for campo, valor in zip(CAMPOS, valores):
        if campo["tipo"] == "numero":
            fila[campo["columna"]] = float(valor) if valor is not None and valor != "" else float("nan")
        else:
            fila[campo["columna"]] = str(valor)
    return pd.DataFrame([fila], columns=COLUMNAS)


COLUMNAS_REGISTRO = ["fecha_hora", "origen", "fecha"] + COLUMNAS + ["estimado", "recomendado", "latencia_ms"]


def registrar(entrada, estimado, recomendado, latencia_ms, origen):
    """Una fila por consulta, siempre con las mismas columnas (base del plan de monitoreo)."""
    fila = {"fecha_hora": datetime.now().isoformat(timespec="seconds"), "origen": origen, **entrada,
            "estimado": round(float(estimado), 2), "recomendado": recomendado, "latencia_ms": round(latencia_ms, 1)}
    pd.DataFrame([fila]).reindex(columns=COLUMNAS_REGISTRO).to_csv(
        REGISTRO, mode="a", index=False, header=not os.path.exists(REGISTRO))


def predecir(*valores):
    """Consulta individual: una proteína, una tienda, un canal y un día."""
    t0 = time.time()
    try:
        df = a_dataframe(valores)
        estimado = max(float(np.ravel(MODELO.predict(df))[0]), 0.0)
        proteina = df.loc[0, "proteina"]
        recomendado = redondear(estimado * FACTOR.get(proteina, 1.0), proteina)
        if proteina in INTERVALO:
            bajo, alto = estimado * INTERVALO[proteina][0], estimado * INTERVALO[proteina][1]
        else:
            bajo, alto = max(estimado + RES_INF, 0.0), max(estimado + RES_SUP, 0.0)
        costo = recomendado * COSTO.get(proteina, 0.0)
        latencia = (time.time() - t0) * 1000
        registrar(df.iloc[0].to_dict(), estimado, recomendado, latencia, "individual")
        return (round(estimado, 2), f"{bajo:.0f} a {alto:.0f} porciones (80 %)",
                f"Pre-ensamblar {recomendado:g} unidades de {proteina}",
                f"Costo estimado del pre-ensamble: S/ {costo:,.2f}")
    except Exception as e:  # la app no se cae frente al usuario
        return (None, "—", "No se pudo calcular la recomendación", f"Error: {e}")


def predecir_lote(archivo):
    """Plan semanal: CSV con una fila por tienda × canal × proteína × día y las columnas del modelo."""
    t0 = time.time()
    try:
        ruta = archivo if isinstance(archivo, str) else archivo.name
        datos = pd.read_csv(ruta)
        faltan = [c for c in COLUMNAS if c not in datos.columns]
        if faltan:
            return pd.DataFrame({"error": [f"Faltan columnas: {faltan}"]}), None
        X = datos[COLUMNAS].copy()
        X[NUMERICAS] = X[NUMERICAS].astype(float)
        for c in COLUMNAS:
            if c not in NUMERICAS:
                X[c] = X[c].astype(str)
        datos["estimado"] = np.clip(np.ravel(MODELO.predict(X)), 0, None)
        claves = [c for c in ["fecha", "tienda", "proteina"] if c in datos.columns]
        plan = datos.groupby(claves, as_index=False)["estimado"].sum()      # un solo lote por cocina
        plan["recomendado"] = [redondear(e * FACTOR.get(p, 1.0), p) for e, p in zip(plan["estimado"], plan["proteina"])]
        plan["costo_S/"] = (plan["recomendado"] * plan["proteina"].map(COSTO)).round(2)
        plan["estimado"] = plan["estimado"].round(1)
        latencia = (time.time() - t0) * 1000
        for _, f in plan.iterrows():
            registrar({k: f[k] for k in claves}, f["estimado"], f["recomendado"], latencia / max(len(plan), 1), "lote")
        salida = "plan_preensamble.csv"
        plan.to_csv(salida, index=False)
        return plan, salida
    except Exception as e:
        return pd.DataFrame({"error": [str(e)]}), None


def control(campo):
    """El control sale de config_app.json: lista, casilla (0/1), slider o número."""
    etiqueta = campo["etiqueta"]
    if campo["tipo"] == "categoria":
        return gr.Dropdown(choices=campo["opciones"], value=campo["valor"], label=etiqueta)
    if campo.get("control") == "casilla":
        return gr.Checkbox(value=bool(campo["valor"]), label=etiqueta)
    if campo.get("control") == "slider":
        return gr.Slider(minimum=campo["min"], maximum=campo["max"], step=campo.get("paso", 1),
                         value=campo["valor"], label=etiqueta)
    return gr.Number(value=campo["valor"], label=etiqueta, minimum=campo.get("min"), maximum=campo.get("max"))


SECCIONES = [
    ("¿Qué y dónde?", ["tienda", "canal", "proteina", "dia_semana"]),
    ("Ventas del mismo día en semanas anteriores (porciones)",
     ["lag_1sem", "lag_2sem", "lag_3sem", "lag_4sem", "prom_4sem", "prom_semana_anterior"]),
    ("Calendario", ["feriado_oficial", "festivo_comercial", "nochebuena_nochevieja", "vispera_feriado", "feriados_en_lags"]),
]

with gr.Blocks(title=CONFIG.get("titulo", "Planificador de pre-ensamble")) as demo:
    gr.Markdown(f"# {CONFIG.get('titulo', 'Planificador de pre-ensamble')}\n"
                "Pronóstico de demanda y cantidad recomendada de pre-ensamble por proteína. "
                "Las cantidades las calcula el modelo; la regla de negocio aplica el colchón elegido por Operaciones.")
    with gr.Tab("Consulta individual"):
        with gr.Row():
            with gr.Column(scale=3):
                controles = {}
                for titulo, columnas in SECCIONES:
                    gr.Markdown(f"### {titulo}")
                    with gr.Row():
                        for col in columnas:
                            controles[col] = control(next(c for c in CAMPOS if c["columna"] == col))
                boton = gr.Button("Calcular recomendación", variant="primary")
            with gr.Column(scale=2):
                gr.Markdown("### Resultado")
                salida_rec = gr.Textbox(label="Recomendación")
                salida_est = gr.Number(label="Demanda estimada (porciones)", precision=2)
                salida_int = gr.Textbox(label="Rango probable")
                salida_costo = gr.Textbox(label="Costo")
        entradas = [controles[c] for c in COLUMNAS]   # en el orden de la firma
        boton.click(predecir, inputs=entradas, outputs=[salida_est, salida_int, salida_rec, salida_costo],
                    api_name="predecir")
        if CONFIG.get("ejemplos"):
            gr.Examples(examples=CONFIG["ejemplos"], inputs=entradas)
    with gr.Tab("Plan semanal (lote)"):
        gr.Markdown("Suba el CSV que genera el proceso del lunes 7:00 a. m. (una fila por tienda × canal × proteína × día). "
                    "La app suma los canales y devuelve la cantidad a pre-ensamblar por tienda, proteína y día.")
        archivo = gr.File(label="CSV de la semana", file_types=[".csv"])
        boton_lote = gr.Button("Generar plan semanal", variant="primary")
        tabla = gr.Dataframe(label="Plan de pre-ensamble")
        descarga = gr.File(label="Descargar plan")
        boton_lote.click(predecir_lote, inputs=archivo, outputs=[tabla, descarga], api_name="predecir_lote")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
