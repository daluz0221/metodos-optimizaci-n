"""
Método de la Interpolación Cuadrada Sucesiva (Quadratic Interpolation)
=======================================================================
Encuentra el mínimo (o máximo) de una función unimodal f(x) aproximando
la función con un polinomio cuadrático a través de tres puntos x0 < x1 < x2
y hallando el vértice de esa parábola. El proceso se repite actualizando los
tres puntos hasta que converge.

Muestra:
  - Tabla de iteraciones con pandas
  - Gráfica de la función con el óptimo marcado y la parábola de la
    última iteración
  - Gráfica del error relativo por iteración
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp


# ──────────────────────────────────────────────────────────────────────────────
# FUNCIÓN OBJETIVO — modifica aquí para cambiar la función a evaluar
# ──────────────────────────────────────────────────────────────────────────────
_x = sp.Symbol("x")
_expr = 2*sp.sin(_x) - _x**2/10   # Mínimo analítico en x = 20

def f(x):
    """Función objetivo (ejemplo: 3x² - 120x + 100). Modifica la expresión _expr."""
    return float(_expr.subs(_x, x))


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITMO DE INTERPOLACIÓN CUADRADA SUCESIVA
# ──────────────────────────────────────────────────────────────────────────────
def interpolacion_cuadrada(func, x0, x1, x2, tol=1e-6, max_iter=100):
    """
    Aplica el método de Interpolación Cuadrada Sucesiva para encontrar el
    mínimo de func, partiendo de tres puntos iniciales x0 < x1 < x2.

    Parámetros
    ----------
    func     : función unimodal a evaluar
    x0, x1, x2 : tres puntos iniciales (deben cumplir x0 < x1 < x2 y
                  f(x1) < f(x0), f(x1) < f(x2) para un mínimo)
    tol      : tolerancia para el error relativo (%) — criterio de parada
    max_iter : número máximo de iteraciones

    Retorna
    -------
    dict con:
        'optimo' : punto óptimo aproximado
        'f_opt'  : valor de la función en el óptimo
        'iter'   : número de iteraciones realizadas
        'df'     : DataFrame con la tabla completa de iteraciones
        'listas' : diccionario de listas individuales
    """
    iters    = []
    x0_list  = []
    x1_list  = []
    x2_list  = []
    fx0_list = []
    fx1_list = []
    fx2_list = []
    xopt_list = []
    fxopt_list = []
    errores  = []

    xopt_prev = None

    for i in range(max_iter):
        f0, f1, f2 = func(x0), func(x1), func(x2)

        # Numerador y denominador de la fórmula del vértice de la parábola
        num = (
            f0 * (x1**2 - x2**2)
            + f1 * (x2**2 - x0**2)
            + f2 * (x0**2 - x1**2)
        )
        den = (
            f0 * (x1 - x2)
            + f1 * (x2 - x0)
            + f2 * (x0 - x1)
        )

        if abs(den) < 1e-14:
            # Denominador nulo: la parábola es plana; se usa x1 como óptimo
            xopt = x1
        else:
            xopt = 0.5 * num / den

        fxopt = func(xopt)

        if xopt_prev is not None and xopt != 0:
            error = (xopt - xopt_prev) / xopt * 100
        elif xopt_prev is not None:
            error = (xopt - xopt_prev) * 100
        else:
            error = 100.0

        iters.append(i)
        x0_list.append(x0)
        x1_list.append(x1)
        x2_list.append(x2)
        fx0_list.append(f0)
        fx1_list.append(f1)
        fx2_list.append(f2)
        xopt_list.append(xopt)
        fxopt_list.append(fxopt)
        errores.append(error)

        if xopt_prev is not None and abs(error) < tol:
            break

        # Actualizar los tres puntos: conservar la terna con el mínimo al centro
        puntos = sorted([(x0, f0), (x1, f1), (x2, f2), (xopt, fxopt)],
                        key=lambda p: p[0])
        # Quedarse con la terna de tres puntos consecutivos alrededor del mínimo
        min_idx = min(range(len(puntos)), key=lambda k: puntos[k][1])
        lo = max(0, min(min_idx - 1, len(puntos) - 3))
        x0 = puntos[lo][0]
        x1 = puntos[lo + 1][0]
        x2 = puntos[lo + 2][0]

        xopt_prev = xopt

    listas = {
        "i":       iters,
        "x0":      x0_list,
        "x1":      x1_list,
        "x2":      x2_list,
        "f(x0)":   fx0_list,
        "f(x1)":   fx1_list,
        "f(x2)":   fx2_list,
        "x_opt":   xopt_list,
        "f(x_opt)": fxopt_list,
        "Error":   errores,
    }

    df_tabla = pd.DataFrame(listas)

    return {
        "optimo":  xopt_list[-1],
        "f_opt":   fxopt_list[-1],
        "iter":    len(iters),
        "df":      df_tabla,
        "listas":  listas,
    }


# ──────────────────────────────────────────────────────────────────────────────
# VISUALIZACIÓN — tabla en consola
# ──────────────────────────────────────────────────────────────────────────────
def mostrar_tabla(df):
    """Imprime el DataFrame de iteraciones con formato legible."""
    import sys
    enc = getattr(sys.stdout, "encoding", None) or ""
    pd.set_option("display.float_format", "{:.8f}".format)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)

    try:
        from tabulate import tabulate
        tablefmt = "fancy_grid" if enc.lower().startswith("utf") else "grid"
        tabla_str = tabulate(df, headers="keys", tablefmt=tablefmt,
                             floatfmt=".8f", showindex=False)
        tabla_str = tabla_str.replace(".", ",")
        print("\n" + "=" * 90)
        print("  TABLA DE ITERACIONES - METODO DE INTERPOLACION CUADRADA SUCESIVA")
        print("=" * 90)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 90)
        print("  TABLA DE ITERACIONES - METODO DE INTERPOLACION CUADRADA SUCESIVA")
        print("=" * 90)
        out = df.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 90)


# ──────────────────────────────────────────────────────────────────────────────
# VISUALIZACIÓN — gráficas
# ──────────────────────────────────────────────────────────────────────────────
def graficar(func, resultado, x0_orig, x2_orig):
    """
    Genera dos subplots:
      1. Curva de f(x) con el óptimo marcado y la parábola interpolante
         de la última iteración.
      2. Evolución del error relativo por iteración.
    """
    optimo = resultado["optimo"]
    f_opt  = resultado["f_opt"]
    listas = resultado["listas"]

    ancho  = x2_orig - x0_orig
    margen = max(ancho * 0.4, 2.0)
    x_min  = x0_orig - margen
    x_max  = x2_orig + margen
    x_vals = np.linspace(x_min, x_max, 600)
    y_vals = np.array([func(v) for v in x_vals])

    y_min, y_max = np.nanmin(y_vals), np.nanmax(y_vals)
    if y_max > y_min:
        pad = (y_max - y_min) * 0.1 + 1e-9
        y_lim_inf, y_lim_sup = y_min - pad, y_max + pad
    else:
        y_lim_inf, y_lim_sup = y_min - 1, y_max + 1

    # Parábola interpolante de la última iteración
    xp0 = listas["x0"][-1]
    xp1 = listas["x1"][-1]
    xp2 = listas["x2"][-1]
    fp0 = listas["f(x0)"][-1]
    fp1 = listas["f(x1)"][-1]
    fp2 = listas["f(x2)"][-1]

    pts = np.array([xp0, xp1, xp2])
    vals = np.array([fp0, fp1, fp2])
    try:
        coeffs = np.polyfit(pts, vals, 2)
        y_parab = np.polyval(coeffs, x_vals)
    except Exception:
        y_parab = None

    fig = plt.figure(figsize=(13, 9))
    fig.suptitle("Método de Interpolación Cuadrada Sucesiva", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)

    # ── Subplot 1: Función ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(x_vals, y_vals, color="steelblue", linewidth=2, label=r"$f(x)$")
    if y_parab is not None:
        ax1.plot(x_vals, y_parab, color="purple", linewidth=1.4,
                 linestyle="-.", label="Parábola (última iter.)")
    ax1.axvline(optimo, color="orange", linewidth=1.2, linestyle=":",
                label=f"Óptimo ≈ {optimo:.8f}")
    ax1.scatter([optimo], [f_opt], color="red", zorder=5, s=80,
                label=f"f(óptimo) = {f_opt:.6f}")
    ax1.scatter([xp0, xp1, xp2], [fp0, fp1, fp2], color="green",
                zorder=4, s=40, marker="s", label="x0, x1, x2 (última iter.)")

    ax1.set_ylim(y_lim_inf, y_lim_sup)
    ax1.set_title("Gráfica de la función $f(x)$", fontsize=12)
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$f(x)$")
    ax1.legend(fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # ── Subplot 2: Error relativo ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    iter_nums = listas["i"]
    errores   = listas["Error"]

    ax2.plot(iter_nums, errores, color="crimson", marker="o",
             markersize=4, linewidth=1.8, label="Error (%)")
    if all(e > 0 for e in errores):
        ax2.set_yscale("log")
    err_final = errores[-1]
    ax2.axhline(err_final, color="gray", linestyle="--", linewidth=1,
                label=f"Error final = {err_final:.4f} %")
    ax2.set_title("Convergencia del error", fontsize=12)
    ax2.set_xlabel("Iteración $i$")
    ax2.set_ylabel("Error (%)")
    ax2.legend(fontsize=9)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# BLOQUE PRINCIPAL — configura aquí los parámetros del problema
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X0     = 0.0    # Primer punto inicial
    X1     = 15.0   # Segundo punto inicial (debe tener f(x1) < f(x0) y f(x1) < f(x2))
    X2     = 35.0   # Tercer punto inicial
    TOL    = 1e-6   # Tolerancia del error relativo (%)
    MAX_IT = 50     # Número máximo de iteraciones

    print(f"\nFunción: f(x) = {_expr}")
    print(f"Puntos iniciales: x0={X0}, x1={X1}, x2={X2}")
    print(f"  f(x0)={f(X0):.4f}, f(x1)={f(X1):.4f}, f(x2)={f(X2):.4f}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    resultado = interpolacion_cuadrada(f, X0, X1, X2, tol=TOL, max_iter=MAX_IT)

    optimo = resultado["optimo"]
    f_opt  = resultado["f_opt"]
    n_it   = resultado["iter"]

    print(f"\nÓptimo aproximado : {optimo:.10f}")
    print(f"f(óptimo)         : {f_opt:.10f}")
    print(f"Iteraciones       : {n_it}")

    mostrar_tabla(resultado["df"])
    graficar(f, resultado, X0, X2)
