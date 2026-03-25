"""
Método de Newton-Raphson (búsqueda de raíces)
=============================================
Encuentra la raíz de f(x) partiendo de una estimación inicial x0.
En cada iteración calcula:
        x_{i+1} = x_i - f(x_i) / f'(x_i)

La derivada f'(x) se obtiene simbólicamente con SymPy, garantizando
exactitud analítica sin necesidad de diferencias finitas.

Muestra:
  - Tabla de iteraciones con pandas
  - Gráfica de la función con la raíz marcada y la tangente de la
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
_x    = sp.Symbol("x")
_expr = 3*_x**2 - 120*_x + 100          # Expresión simbólica de f(x)
_dexpr = sp.diff(_expr, _x)             # f'(x) calculada con SymPy

def f(x):
    """Función objetivo. Modifica la expresión _expr."""
    return float(_expr.subs(_x, x))

def df(x):
    """Derivada de la función objetivo, obtenida simbólicamente con SymPy."""
    return float(_dexpr.subs(_x, x))


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITMO DE NEWTON-RAPHSON
# ──────────────────────────────────────────────────────────────────────────────
def newton_raphson(func, dfunc, x0, tol=1e-6, max_iter=100):
    """
    Aplica el método de Newton-Raphson para encontrar la raíz de func
    partiendo de la estimación inicial x0.

    Parámetros
    ----------
    func    : función objetivo f(x)
    dfunc   : derivada f'(x)
    x0      : estimación inicial
    tol     : tolerancia para el error relativo (%) — criterio de parada
    max_iter: número máximo de iteraciones

    Retorna
    -------
    dict con:
        'raiz'   : raíz aproximada
        'iter'   : número de iteraciones realizadas
        'df'     : DataFrame con la tabla completa de iteraciones
        'listas' : diccionario de listas individuales
    """
    iters    = []
    xi_list  = []
    fxi_list = []
    dfxi_list = []
    xi1_list = []
    errores  = []

    xi = float(x0)

    for i in range(max_iter):
        fxi  = func(xi)
        dfxi = dfunc(xi)

        if abs(dfxi) < 1e-14:
            raise ZeroDivisionError(
                f"La derivada es cero en x = {xi:.8f}. "
                "Elige un punto inicial diferente."
            )

        xi1 = xi - fxi / dfxi

        if xi1 != 0:
            error = (xi1 - xi) / xi1 * 100
        else:
            error = (xi1 - xi) * 100

        iters.append(i)
        xi_list.append(xi)
        fxi_list.append(fxi)
        dfxi_list.append(dfxi)
        xi1_list.append(xi1)
        errores.append(error)

        if i > 0 and abs(error) < tol:
            break

        xi = xi1

    listas = {
        "i":         iters,
        "xi":        xi_list,
        "f(xi)":     fxi_list,
        "f'(xi)":    dfxi_list,
        "x_{i+1}":   xi1_list,
        "Error":     errores,
    }

    df_tabla = pd.DataFrame(listas)

    return {
        "raiz":   xi1_list[-1],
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
        print("  TABLA DE ITERACIONES - METODO DE NEWTON-RAPHSON")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE NEWTON-RAPHSON")
        print("=" * 80)
        out = df.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 80)


# ──────────────────────────────────────────────────────────────────────────────
# VISUALIZACIÓN — gráficas
# ──────────────────────────────────────────────────────────────────────────────
def graficar(func, dfunc, resultado, x0_orig):
    """
    Genera dos subplots:
      1. Curva de f(x) con la raíz aproximada marcada y la recta tangente
         en el último punto xi evaluado.
      2. Evolución del error relativo por iteración.
    """
    raiz   = resultado["raiz"]
    listas = resultado["listas"]

    # Rango centrado alrededor de x0 y la raíz encontrada
    centro = (x0_orig + raiz) / 2
    ancho  = max(abs(x0_orig - raiz) * 1.5, 10.0)
    x_min  = centro - ancho
    x_max  = centro + ancho
    x_vals = np.linspace(x_min, x_max, 600)
    y_vals = np.array([func(v) for v in x_vals])

    y_min, y_max = np.nanmin(y_vals), np.nanmax(y_vals)
    if y_max > y_min:
        pad = (y_max - y_min) * 0.1 + 1e-9
        y_lim_inf, y_lim_sup = y_min - pad, y_max + pad
    else:
        y_lim_inf, y_lim_sup = y_min - 1, y_max + 1

    fig = plt.figure(figsize=(13, 9))
    fig.suptitle("Método de Newton-Raphson", fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)

    # ── Subplot 1: Función ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(x_vals, y_vals, color="steelblue", linewidth=2, label=r"$f(x)$")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.axvline(raiz, color="orange", linewidth=1.2, linestyle=":",
                label=f"Raíz ≈ {raiz:.8f}")
    ax1.scatter([raiz], [func(raiz)], color="red", zorder=5, s=60,
                label="Raíz aproximada")

    # Recta tangente en el último xi
    xi_last  = listas["xi"][-1]
    fxi_last = listas["f(xi)"][-1]
    dxi_last = listas["f'(xi)"][-1]
    tang_x = np.array([x_min, x_max])
    tang_y = fxi_last + dxi_last * (tang_x - xi_last)
    ax1.plot(tang_x, tang_y, color="purple", linewidth=1.2, linestyle="-.",
             label=f"Tangente en x={xi_last:.4f}")
    ax1.scatter([xi_last], [fxi_last], color="green", zorder=4, s=50, marker="D",
                label=f"xi = {xi_last:.6f}")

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
    X0     = 40.0   # Estimación inicial de la raíz
    TOL    = 1e-6   # Tolerancia del error relativo (%)
    MAX_IT = 50     # Número máximo de iteraciones

    print(f"\nFunción : f(x)  = {_expr}")
    print(f"Derivada: f'(x) = {_dexpr}")
    print(f"Estimación inicial: x0 = {X0}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    try:
        resultado = newton_raphson(f, df, X0, tol=TOL, max_iter=MAX_IT)
    except ZeroDivisionError as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    raiz = resultado["raiz"]
    n_it = resultado["iter"]

    print(f"\nRaíz aproximada : {raiz:.10f}")
    print(f"f(raíz)         : {f(raiz):.2e}")
    print(f"Iteraciones     : {n_it}")

    mostrar_tabla(resultado["df"])
    graficar(f, df, resultado, X0)
