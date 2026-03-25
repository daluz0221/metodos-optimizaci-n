"""
Método de la Razón Dorada (Golden Section Search)
==================================================
Encuentra el mínimo (o máximo) de una función unimodal f(x) en el intervalo
[a, b]. En cada iteración se evalúa f en dos puntos interiores x1 y x2
separados por la razón áurea φ = (√5 - 1) / 2, descartando la subregión
que no puede contener el óptimo.

Muestra:
  - Tabla de iteraciones con pandas
  - Gráfica de la función con el óptimo marcado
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
_expr = 3*_x**2 - 120*_x + 100   # Mínimo analítico en x = 20

def f(x):
    """Función objetivo (ejemplo: 3x² - 120x + 100). Modifica la expresión _expr."""
    return float(_expr.subs(_x, x))


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITMO DE LA RAZÓN DORADA
# ──────────────────────────────────────────────────────────────────────────────
PHI = (np.sqrt(5) - 1) / 2   # ≈ 0.61803

def razon_dorada(func, a, b, tol=1e-6, max_iter=100, buscar="min"):
    """
    Aplica el método de la Razón Dorada para encontrar el mínimo (o máximo)
    de func en [a, b].

    Parámetros
    ----------
    func      : función unimodal a evaluar
    a         : extremo inferior del intervalo
    b         : extremo superior del intervalo
    tol       : tolerancia para el error relativo (%) — criterio de parada
    max_iter  : número máximo de iteraciones
    buscar    : 'min' para mínimo, 'max' para máximo

    Retorna
    -------
    dict con:
        'optimo' : punto óptimo aproximado
        'f_opt'  : valor de la función en el óptimo
        'iter'   : número de iteraciones realizadas
        'df'     : DataFrame con la tabla completa de iteraciones
        'listas' : diccionario de listas individuales
    """
    sign = 1 if buscar == "min" else -1   # invertir f para buscar máximo

    iters   = []
    xl_list = []
    xu_list = []
    x1_list = []
    x2_list = []
    f_x1    = []
    f_x2    = []
    d_list  = []
    errores = []

    xopt_prev = None

    for i in range(max_iter):
        d  = PHI * (b - a)
        x1 = a + d
        x2 = b - d

        fx1 = func(x1)
        fx2 = func(x2)

        # Punto óptimo estimado en esta iteración
        if sign * fx1 < sign * fx2:
            xopt = x1
        else:
            xopt = x2

        if xopt_prev is not None and xopt != 0:
            error = (xopt - xopt_prev) / xopt * 100
        elif xopt_prev is not None:
            error = (xopt - xopt_prev) * 100
        else:
            error = 100.0

        iters.append(i)
        xl_list.append(a)
        xu_list.append(b)
        x1_list.append(x1)
        x2_list.append(x2)
        f_x1.append(fx1)
        f_x2.append(fx2)
        d_list.append(d)
        errores.append(error)

        if xopt_prev is not None and abs(error) < tol:
            break

        # Descartar subintervalo que no contiene el óptimo
        if sign * fx1 < sign * fx2:
            a = x1   # mantener [x1, b]: f más bajo a la derecha → mínimo en [x1, b]
        else:
            b = x2   # mantener [a, x2]: f más bajo a la izquierda → mínimo en [a, x2]

        xopt_prev = xopt

    listas = {
        "i":      iters,
        "xl":     xl_list,
        "x1":     x1_list,
        "x2":     x2_list,
        "xu":     xu_list,
        "f(x1)":  f_x1,
        "f(x2)":  f_x2,
        "d":      d_list,
        "Error":  errores,
    }

    df_tabla = pd.DataFrame(listas)

    optimo_final = (a + b) / 2

    return {
        "optimo":  optimo_final,
        "f_opt":   func(optimo_final),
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
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE LA RAZON DORADA")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE LA RAZON DORADA")
        print("=" * 80)
        out = df.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 80)


# ──────────────────────────────────────────────────────────────────────────────
# VISUALIZACIÓN — gráficas
# ──────────────────────────────────────────────────────────────────────────────
def graficar(func, resultado, a_orig, b_orig):
    """
    Genera dos subplots:
      1. Curva de f(x) con el punto óptimo marcado y los puntos x1, x2
         de la última iteración.
      2. Evolución del error relativo por iteración.
    """
    optimo = resultado["optimo"]
    f_opt  = resultado["f_opt"]
    listas = resultado["listas"]

    ancho  = b_orig - a_orig
    margen = max(ancho * 0.6, 2.0)
    x_min  = a_orig - margen
    x_max  = b_orig + margen
    x_vals = np.linspace(x_min, x_max, 600)
    y_vals = np.array([func(v) for v in x_vals])

    y_min, y_max = np.nanmin(y_vals), np.nanmax(y_vals)
    if y_max > y_min:
        pad = (y_max - y_min) * 0.1 + 1e-9
        y_lim_inf, y_lim_sup = y_min - pad, y_max + pad
    else:
        y_lim_inf, y_lim_sup = y_min - 1, y_max + 1

    fig = plt.figure(figsize=(13, 9))
    fig.suptitle("Método de la Razón Dorada", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)

    # ── Subplot 1: Función ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(x_vals, y_vals, color="steelblue", linewidth=2, label=r"$f(x)$")
    ax1.axvline(optimo, color="orange", linewidth=1.2, linestyle=":",
                label=f"Óptimo ≈ {optimo:.8f}")
    ax1.scatter([optimo], [f_opt], color="red", zorder=5, s=80,
                label=f"f(óptimo) = {f_opt:.6f}")

    # Puntos x1 y x2 de la última iteración
    x1_last = listas["x1"][-1]
    x2_last = listas["x2"][-1]
    ax1.scatter([x1_last, x2_last],
                [func(x1_last), func(x2_last)],
                color="purple", zorder=4, s=40, marker="^",
                label="x1, x2 (última iter.)")

    ax1.axvspan(a_orig, b_orig, alpha=0.08, color="green",
                label=f"Intervalo [{a_orig}, {b_orig}]")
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
    A      = 0.0    # Extremo inferior del intervalo
    B      = 4.0   # Extremo superior del intervalo
    TOL    = 1e-6   # Tolerancia del error relativo (%)
    MAX_IT = 100    # Número máximo de iteraciones
    BUSCAR = "min"  # 'min' para mínimo, 'max' para máximo

    print(f"\nFunción: f(x) = {_expr}")
    print(f"Intervalo inicial: [{A}, {B}]")
    print(f"Buscando: {BUSCAR}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    resultado = razon_dorada(f, A, B, tol=TOL, max_iter=MAX_IT, buscar=BUSCAR)

    optimo = resultado["optimo"]
    f_opt  = resultado["f_opt"]
    n_it   = resultado["iter"]

    print(f"\nÓptimo aproximado : {optimo:.10f}")
    print(f"f(óptimo)         : {f_opt:.10f}")
    print(f"Iteraciones       : {n_it}")

    mostrar_tabla(resultado["df"])
    graficar(f, resultado, A, B)
