"""
Optimización multidimensional — Búsqueda aleatoria (Random Search)
==================================================================
Minimiza una función f(x₁, …, xₙ) evaluando un número fijo de puntos
elegidos al azar dentro de un hiperrectángulo [a₁,b₁] × … × [aₙ,bₙ].

En cada muestra se guarda el mejor valor encontrado hasta el momento
(mínimo de f si se busca un mínimo). No usa derivadas.

Para n = 2: contornos de f, todos los puntos muestreados y el mejor;
segunda figura: evolución del mejor valor f* frente al índice de muestra.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp


# ──────────────────────────────────────────────────────────────────────────────
# FUNCIÓN OBJETIVO — modifica _expr y _vars
# ──────────────────────────────────────────────────────────────────────────────
_x, _y = sp.symbols("x y", real=True)
# Parábola elíptica: mínimo global en (2, -1) con f = 0
_expr = _y - _x - 2*_x**2 - 2*_x*_y - _y**2

_vars = (_x, _y)


def f_vec(x,y):
    """Evalúa f en un vector numpy de dimensión n."""
    
    return float(_expr.subs(_x, x).subs(_y, y))


# ──────────────────────────────────────────────────────────────────────────────
# BÚSQUEDA ALEATORIA MULTIDIMENSIONAL
# ──────────────────────────────────────────────────────────────────────────────
def busqueda_aleatoria(
    limites_x,
    limites_y,
    n_intentos=500,
    maximizar=False,
):

    N_iteraciones = 100
    mejor_f = -1e9
    mejor_x = None
    mejor_y = None
 
    intentos = []
    mejor_x_list = []
    mejor_y_list = []
    mejor_f_list = []



    for intento in range(n_intentos):
        r = np.random.rand()
        x = limites_x[0] + r * (limites_x[1] - limites_x[0])
        y = limites_y[0] + r * (limites_y[1] - limites_y[0])
        f = f_vec(x, y)
        if f > mejor_f:
            mejor_f = f
            mejor_x = x
            mejor_y = y
        if intento % N_iteraciones == 0 or intento == n_intentos - 1:
            intentos.append(intento)
            mejor_x_list.append(mejor_x)
            mejor_y_list.append(mejor_y)
            mejor_f_list.append(mejor_f)
    


    listas = {
        "intentos": intentos,
        "mejor_x": mejor_x_list,
        "mejor_y": mejor_y_list,
        "mejor_f": mejor_f_list,
    }
    df = pd.DataFrame(listas)
    return {
        "optimo": (mejor_x, mejor_y),
        "f_opt": mejor_f,
        "df": df,
        "listas": listas,
    }


# ──────────────────────────────────────────────────────────────────────────────
def mostrar_tabla(df, max_filas=25):
    """Imprime el DataFrame; si hay muchas filas, muestra las primeras y últimas."""
    import sys

    enc = getattr(sys.stdout, "encoding", None) or ""
    pd.set_option("display.float_format", "{:.8f}".format)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)

    n = len(df)
    if n > max_filas:
        mitad = max_filas // 2
        separador = pd.DataFrame([{c: "..." for c in df.columns}])
        df_show = pd.concat([df.head(mitad), separador, df.tail(mitad)], ignore_index=True)
    else:
        df_show = df

    try:
        from tabulate import tabulate

        tablefmt = "fancy_grid" if enc.lower().startswith("utf") else "grid"
        tabla_str = tabulate(
            df_show, headers="keys", tablefmt=tablefmt, floatfmt=".8f", showindex=False
        )
        tabla_str = tabla_str.replace(".", ",")
        print("\n" + "=" * 80)
        print("  TABLA DE MUESTRAS - BÚSQUEDA ALEATORIA MULTIDIMENSIONAL")
        if n > max_filas:
            print(f"  (mostrando {max_filas // 2} primeras y {max_filas // 2} últimas de {n} filas)")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE MUESTRAS - BÚSQUEDA ALEATORIA MULTIDIMENSIONAL")
        print("=" * 80)
        out = df_show.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 80)


# ──────────────────────────────────────────────────────────────────────────────
def graficar_2d(func, resultado, limites_inf, limites_sup):
    """
    n = 2: contornos, puntos muestreados, estrella en el mejor hallado;
    subplot inferior: f* vs índice de muestra.
    """
    traj_mejor = resultado["trayectoria_mejor"]
    muestras = resultado["muestras"]
    if muestras.shape[1] != 2:
        print("La gráfica 2D solo aplica cuando hay exactamente 2 variables.")
        return

    low = np.asarray(limites_inf, dtype=float).ravel()
    high = np.asarray(limites_sup, dtype=float).ravel()
    optimo = resultado["optimo"]
    listas = resultado["listas"]

    gx = np.linspace(low[0], high[0], 120)
    gy = np.linspace(low[1], high[1], 120)
    X, Y = np.meshgrid(gx, gy)
    Z = np.vectorize(lambda a, b: func(np.array([a, b])))(X, Y)

    fig = plt.figure(figsize=(13, 9))
    fig.suptitle(
        "Optimización multidimensional — búsqueda aleatoria",
        fontsize=15,
        fontweight="bold",
    )
    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.45)

    ax1 = fig.add_subplot(gs[0])
    cs = ax1.contourf(X, Y, Z, levels=35, cmap="viridis", alpha=0.85)
    ax1.contour(X, Y, Z, levels=15, colors="k", linewidths=0.4, alpha=0.5)
    plt.colorbar(cs, ax=ax1, label=r"$f(x,y)$")
    ax1.scatter(
        muestras[:, 0],
        muestras[:, 1],
        c="white",
        s=12,
        alpha=0.7,
        edgecolors="k",
        linewidths=0.3,
        label="Muestras",
    )
    ax1.plot(
        traj_mejor[:, 0],
        traj_mejor[:, 1],
        color="orange",
        linewidth=1.2,
        alpha=0.85,
        label=r"Trayectoria de $x^*$ (mejor hasta ahora)",
    )
    ax1.scatter([optimo[0]], [optimo[1]], c="red", s=120, zorder=6, marker="*", label="Mejor final")
    ax1.set_xlim(low[0], high[0])
    ax1.set_ylim(low[1], high[1])
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")
    ax1.set_title("Contornos y puntos aleatorios")
    ax1.legend(fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = fig.add_subplot(gs[1])
    fstar = listas["f* (mejor hasta ahora)"]
    ii = listas["i"]
    ax2.plot(ii, fstar, color="crimson", linewidth=1.8, label=r"$f^*$ (mejor hasta ahora)")
    ax2.set_xlabel("Índice de muestra $i$")
    ax2.set_ylabel(r"$f^*$")
    ax2.set_title("Progreso del mejor valor encontrado")
    ax2.legend(fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Dominio de búsqueda [a_x, b_x] × [a_y, b_y]
    LIMITES_INF = np.array([-2.0, 2.0])
    LIMITES_SUP = np.array([1.0, 3.0])
    N_MUESTRAS = 1000

    print(f"\nFunción (SymPy): f = {_expr}")
    print(
        f"Dominio: x en [{LIMITES_INF[0]}, {LIMITES_SUP[0]}], "
        f"y en [{LIMITES_INF[1]}, {LIMITES_SUP[1]}]"
    )
    print(f"Muestras: {N_MUESTRAS}")

    resultado = busqueda_aleatoria(
        LIMITES_INF,
        LIMITES_SUP,
        n_intentos=N_MUESTRAS,
        maximizar=False,
    )

    opt = resultado["optimo"]
    print(f"\nMejor punto hallado : {opt}")
    print(f"f (mejor)           : {resultado['f_opt']:.12f}")

    mostrar_tabla(resultado["df"])
    # if len(_vars) == 2:
    #     graficar_2d(f_vec, resultado, LIMITES_INF, LIMITES_SUP)
