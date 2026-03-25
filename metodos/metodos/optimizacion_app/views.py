from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from django.http import Http404
from django.shortcuts import render

from .forms import FORMULARIOS, metodos_por_categoria, obtener_formulario
from .plotting import (
    grafico_error,
    grafico_funcion_1d,
    grafico_funcion_1d_opt,
    grafico_funcion_2d_contorno,
    importar_func_plot,
    rango_x_desde_form,
)
from .registry import Categoria, METODOS


def _fmt_val(v: Any) -> str:
    if isinstance(v, (tuple, list)):
        try:
            inner = ", ".join(f"{float(np.asarray(x, dtype=float).item()):.8g}" for x in v)
        except (TypeError, ValueError):
            inner = ", ".join(str(x) for x in v)
        return f"({inner})"
    try:
        return f"{float(np.asarray(v, dtype=float).item()):.10g}"
    except (TypeError, ValueError):
        return str(v)


def _df_a_tabla(df: pd.DataFrame) -> tuple[list[str], list[list[Any]]]:
    df = df.replace({np.nan: None})
    cols = [str(c) for c in df.columns]
    rows: list[list[Any]] = []
    for _, rec in df.iterrows():
        fila = []
        for c in df.columns:
            v = rec[c]
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                fila.append("—")
            else:
                fila.append(v)
        rows.append(fila)
    return cols, rows


def _serie_error_desde_df(df: pd.DataFrame) -> tuple[str | None, list]:
    for nombre in ("error", "errores"):
        if nombre in df.columns:
            return nombre, df[nombre].tolist()
    return None, []


def _etiqueta_funcion(metodo_id: str) -> str:
    if metodo_id == "biseccion" or metodo_id == "falsa_posicion":
        return r"$f(x)=3x^2-120x+100$"
    if metodo_id == "newton_raphson":
        return r"$f(x)=x^3-x-1$"
    if metodo_id == "newton_optimizacion":
        return r"$f(x)=2\sin(x)-x^2/10$"
    if metodo_id == "interpolacion_cuadrada":
        return r"$f(x)=2\sin(x)-x^2/10$"
    if metodo_id == "razon_dorada":
        return r"$f(x)=2\sin(x)-x^2/10$"
    if metodo_id == "busqueda_aleatoria":
        m = __import__("multimdimendiconal1", fromlist=["_expr"])
        return f"f(x, y) = {m._expr}"
    return "f"


def home(request):
    return render(request, "optimizacion_app/home.html")


def categoria(request, slug: str):
    if slug == "raices":
        cat = Categoria.RAICES
        titulo = "Métodos para hallar raíces"
    elif slug == "optimos":
        cat = Categoria.OPTIMOS
        titulo = "Métodos para hallar puntos óptimos"
    else:
        raise Http404("Categoría no encontrada")
    metodos = metodos_por_categoria(cat)
    return render(
        request,
        "optimizacion_app/categoria.html",
        {"titulo": titulo, "metodos": metodos, "slug": slug},
    )


def metodo(request, metodo_id: str):
    if metodo_id not in METODOS or metodo_id not in FORMULARIOS:
        raise Http404("Método no disponible")
    meta = METODOS[metodo_id]

    if request.method == "POST":
        form = obtener_formulario(metodo_id, request.POST)
        if form.is_valid():
            cleaned = form.cleaned_data
            try:
                resultado = meta.ejecutar(**cleaned)
            except Exception as exc:
                return render(
                    request,
                    "optimizacion_app/metodo.html",
                    {
                        "meta": meta,
                        "form": form,
                        "error_ejecucion": str(exc),
                        "categoria_slug": meta.categoria.value,
                    },
                )
            df: pd.DataFrame = resultado["df"]
            cols, rows = _df_a_tabla(df)
            err_col, err_vals = _serie_error_desde_df(df)
            img_func = None
            img_err = None

            kind, fplot = importar_func_plot(metodo_id)

            if kind == "1d":
                xmin, xmax = rango_x_desde_form(metodo_id, cleaned)
                titulo = _etiqueta_funcion(metodo_id)
                if metodo_id in ("biseccion", "falsa_posicion", "newton_raphson"):
                    raiz = float(np.asarray(resultado.get("raiz"), dtype=float).item())
                    img_func = grafico_funcion_1d(
                        fplot, xmin=xmin, xmax=xmax, raiz_x=raiz, titulo=titulo
                    )
                elif metodo_id == "newton_optimizacion":
                    xopt = float(np.asarray(resultado.get("raiz"), dtype=float).item())
                    img_func = grafico_funcion_1d_opt(
                        fplot, xmin=xmin, xmax=xmax, xopt=xopt, titulo=titulo
                    )
                elif metodo_id == "interpolacion_cuadrada":
                    xopt = float(np.asarray(resultado.get("optimo"), dtype=float).item())
                    img_func = grafico_funcion_1d_opt(
                        fplot, xmin=xmin, xmax=xmax, xopt=xopt, titulo=titulo
                    )
                elif metodo_id == "razon_dorada":
                    xopt = float(np.asarray(resultado.get("optimo"), dtype=float).item())
                    img_func = grafico_funcion_1d_opt(
                        fplot, xmin=xmin, xmax=xmax, xopt=xopt, titulo=titulo
                    )
            else:
                titulo = _etiqueta_funcion(metodo_id)
                ox, oy = resultado["optimo"]
                ox = float(np.asarray(ox, dtype=float).item())
                oy = float(np.asarray(oy, dtype=float).item())
                img_func = grafico_funcion_2d_contorno(
                    fplot,
                    x_min=float(cleaned["x_min"]),
                    x_max=float(cleaned["x_max"]),
                    y_min=float(cleaned["y_min"]),
                    y_max=float(cleaned["y_max"]),
                    xopt=ox,
                    yopt=oy,
                    titulo=titulo,
                )

            if err_col:
                img_err = grafico_error(err_vals, titulo="Error por iteración")

            resumen_items = []
            if "raiz" in resultado:
                resumen_items.append(("Punto / raíz", _fmt_val(resultado["raiz"])))
            if "optimo" in resultado:
                resumen_items.append(("Óptimo", _fmt_val(resultado["optimo"])))
            if "f_opt" in resultado:
                resumen_items.append(("f en el óptimo", _fmt_val(resultado["f_opt"])))
            if "iteraciones" in resultado:
                resumen_items.append(("Iteraciones", _fmt_val(resultado["iteraciones"])))
            elif "iter" in resultado:
                resumen_items.append(("Iteraciones", _fmt_val(resultado["iter"])))

            return render(
                request,
                "optimizacion_app/resultado.html",
                {
                    "meta": meta,
                    "cols": cols,
                    "rows": rows,
                    "img_func": img_func,
                    "img_err": img_err,
                    "muestra_error": bool(img_err),
                    "resumen_items": resumen_items,
                    "categoria_slug": meta.categoria.value,
                },
            )
    else:
        form = obtener_formulario(metodo_id)

    return render(
        request,
        "optimizacion_app/metodo.html",
        {
            "meta": meta,
            "form": form,
            "error_ejecucion": None,
            "categoria_slug": meta.categoria.value,
        },
    )
