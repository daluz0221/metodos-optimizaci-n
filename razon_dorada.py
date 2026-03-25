
"""
Está función busca valores máximo o mínimo de una función unimodal en un intervalo [a, b]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp





PHI = (np.sqrt(5) - 1) / 2   # ≈ 0.61803

def func(x):
    return  2*sp.sin(x) - x**2/10


def razon_dorada(xu, xl, error=1e-2,  max_iter=100, buscar="min"):

    iteraciones = []
    xu_list = []
    xl_list = []
    d_list = []
    x1_list = []
    x2_list = []
    fx1_list = []
    fx2_list = []
    error_list = []

    sign = 1 if buscar == "max" else -1   # invertir f para buscar máximo

    for iteracion in range(max_iter):
        d = PHI * (xu - xl)
        x1 = xl + d
        x2 = xu - d

        fx1 = func(x1)
        fx2 = func(x2)
        new_error = abs(x1 - x2)
        iteraciones.append(iteracion)
        xu_list.append(xu)
        xl_list.append(xl)
        d_list.append(d)
        x1_list.append(x1)
        x2_list.append(x2)
        fx1_list.append(fx1)
        fx2_list.append(fx2)
        error_list.append(new_error)

        if new_error < error:
            break

        if sign * fx1 < sign * fx2:
            xu = x1
        else:
            xl = x2

    
    listas = {
        "iteraciones": iteraciones,
        "xu": xu_list,
        "xl": xl_list,
        "d": d_list,
        "x1": x1_list,
        "x2": x2_list,
        "fx1": fx1_list,
        "fx2": fx2_list,
        "error": error_list,
    }

    df = pd.DataFrame(listas)
    return {
        "optimo": (x1 + x2) / 2,
        "iter": len(iteraciones),
        "df": df,
        "listas": listas,
    }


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




if __name__ == "__main__":
    A      = -4.0    # Extremo inferior del intervalo
    B      = 0.0   # Extremo superior del intervalo
    TOL    = 1e-3   # Tolerancia del error relativo (%)
    MAX_IT = 30   # Número máximo de iteraciones
    BUSCAR = "min"  # 'min' para mínimo, 'max' para máximo

    
    print(f"Intervalo inicial: [{A}, {B}]")
    print(f"Buscando: {BUSCAR}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    resultado = razon_dorada(B, A, error=TOL, max_iter=MAX_IT, buscar=BUSCAR)

    optimo = resultado["optimo"]
   
    n_it   = resultado["iter"]

    print(f"\nÓptimo aproximado : {optimo:.10f}")
    print(f"Iteraciones       : {n_it}")

    mostrar_tabla(resultado["df"])
    # graficar(f, resultado, A, B)