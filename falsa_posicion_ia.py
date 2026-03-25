"""
Método de la Falsa Posición (Regula Falsi)
==========================================
Encuentra la raíz de una función continua f(x) en el intervalo [a, b],
donde f(a) y f(b) tienen signos opuestos. En lugar de tomar el punto
medio (bisección), traza una línea secante entre (a, f(a)) y (b, f(b))
y usa su cruce con el eje x como nueva estimación.

Muestra:
  - Tabla de iteraciones con pandas
  - Gráfica de la función con la raíz marcada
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
_expr = 2*sp.sin(_x) - _x**2/10

def f(x):
    """Función objetivo (ejemplo: 3x² - 120x + 100). Modifica la expresión _expr."""
    return float(_expr.subs(_x, x))


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITMO DE FALSA POSICIÓN
# ──────────────────────────────────────────────────────────────────────────────
def falsa_posicion(func, a, b, tol=1e-6, max_iter=100):
    """
    Aplica el método de la Falsa Posición para encontrar la raíz de func en [a, b].

    Parámetros
    ----------
    func     : función continua a evaluar
    a        : extremo inferior del intervalo
    b        : extremo superior del intervalo
    tol      : tolerancia para el error relativo (%) — criterio de parada
    max_iter : número máximo de iteraciones

    Retorna
    -------
    dict con:
        'raiz'   : raíz aproximada
        'iter'   : número de iteraciones realizadas
        'df'     : DataFrame con la tabla completa de iteraciones
        'listas' : diccionario de listas individuales
    """
    if func(a) * func(b) > 0:
        raise ValueError(
            f"f(a) y f(b) deben tener signos opuestos.\n"
            f"  f({a}) = {func(a):.6f},  f({b}) = {func(b):.6f}"
        )

    iters   = []
    xl_list = []
    xu_list = []
    xr_list = []
    f_xl    = []
    f_xu    = []
    f_xr    = []
    f_xl_xr = []
    errores = []

    xr_prev = None

    for i in range(max_iter):
        fa = func(a)
        fb = func(b)

        # Fórmula de la falsa posición (secante entre los extremos)
        xr = b - fb * (a - b) / (fa - fb)
        fr = func(xr)

        if xr_prev is not None and xr != 0:
            error = (xr - xr_prev) / xr * 100
        elif xr_prev is not None:
            error = (xr - xr_prev) * 100
        else:
            error = 100.0

        iters.append(i)
        xl_list.append(a)
        xu_list.append(b)
        xr_list.append(xr)
        f_xl.append(fa)
        f_xu.append(fb)
        f_xr.append(fr)
        f_xl_xr.append(fa * fr)
        errores.append(error)

        if xr_prev is not None and abs(error) < tol:
            break

        if fa * fr < 0:
            b = xr
        elif fr * fb < 0:
            a = xr
        else:
            break

        xr_prev = xr

    listas = {
        "i":          iters,
        "xl":         xl_list,
        "xu":         xu_list,
        "xr":         xr_list,
        "f(xl)":      f_xl,
        "f(xu)":      f_xu,
        "f(xr)":      f_xr,
        "f(xl)f(xr)": f_xl_xr,
        "Error":      errores,
    }

    df_tabla = pd.DataFrame(listas)

    return {
        "raiz":   xr_list[-1],
        "iter":   len(iters),
        "df":     df_tabla,
        "listas": listas,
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
        print("  TABLA DE ITERACIONES - METODO DE FALSA POSICION")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE FALSA POSICION")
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
      1. Curva de f(x) con la raíz aproximada marcada y la recta secante de la
         última iteración.
      2. Evolución del error relativo por iteración.
    """
    raiz   = resultado["raiz"]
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
    fig.suptitle("Método de la Falsa Posición", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)

    # ── Subplot 1: Función ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(x_vals, y_vals, color="steelblue", linewidth=2, label=r"$f(x)$")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.axvline(raiz, color="orange", linewidth=1.2, linestyle=":",
                label=f"Raíz ≈ {raiz:.8f}")
    ax1.scatter([raiz], [func(raiz)], color="red", zorder=5, s=60,
                label="Raíz aproximada")

    # Recta secante de la última iteración
    xl_last = listas["xl"][-1]
    xu_last = listas["xu"][-1]
    sx = np.array([xl_last, xu_last])
    sy = np.array([func(xl_last), func(xu_last)])
    ax1.plot(sx, sy, color="purple", linewidth=1.2, linestyle="-.",
             label="Secante (última iter.)")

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
    A      = 0   # Extremo inferior del intervalo
    B      = 4.0   # Extremo superior del intervalo
    TOL    = 1e-10   # Tolerancia del error relativo (%)
    MAX_IT = 50     # Número máximo de iteraciones

    print(f"\nFunción: f(x) = {_expr}")
    print(f"Intervalo inicial: [{A}, {B}]")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    try:
        resultado = falsa_posicion(f, A, B, tol=TOL, max_iter=MAX_IT)
    except ValueError as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    raiz = resultado["raiz"]
    n_it = resultado["iter"]

    print(f"\nRaíz aproximada : {raiz:.10f}")
    print(f"f(raíz)         : {f(raiz):.2e}")
    print(f"Iteraciones     : {n_it}")

    mostrar_tabla(resultado["df"])
    graficar(f, resultado, A, B)
