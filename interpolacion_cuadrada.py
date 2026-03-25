

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp




def func(x):
    return 2*sp.sin(x) - x**2/10


def interpolacion_cuadratica(x0, x1, x2, error=1e-2, max_iter=100):
    """
    Encuentra un mínimo o un máximo de una función f(x) aproximando	la función con un polinomio cuadrático a través de tres puntos x0 < x1 < x2
    """
    if x0 >= x1 or x1 >= x2:
        raise ValueError("Los puntos deben estar ordenados de menor a mayor")
    
   


    iteraciones = []
    x0_list = []
    x1_list = []
    x2_list = []
    x3_list = []
    f_x0_list = []
    f_x1_list = []
    f_x2_list = []
    f_x3_list = []
    error_list = []

    for iteracion in range(max_iter):
        f_x0 = func(x0)
        f_x1 = func(x1)
        f_x2 = func(x2)
        x3 = (f_x0 * (x1**2 - x2**2) + f_x1 * (x2**2 - x0**2) + f_x2 * (x0**2 - x1**2)) / ((2 * f_x0 * (x1 - x2)) + (2 *f_x1 * (x2 - x0)) + (2 *f_x2 * (x0 - x1)))
        f_x3 = func(x3)
        new_error = abs(x3 - x1)

        iteraciones.append(iteracion)
        x0_list.append(x0)
        x1_list.append(x1)
        x2_list.append(x2)
        x3_list.append(x3)
        f_x0_list.append(f_x0)
        f_x1_list.append(f_x1)
        f_x2_list.append(f_x2)
        f_x3_list.append(f_x3)
        error_list.append(new_error)

        if new_error < error:
            break
        
        if f_x3 > f_x1 and x3 > x1:
            x0 = x1
            x1 = x3
        elif f_x3 > f_x1 and x3 < x1:
            x2 = x1
            x1 = x3
   


    listas = {
        "iteraciones": iteraciones,
        "x0": x0_list,
        "x1": x1_list,
        "x2": x2_list,
        "x3": x3_list,
        "f_x0": f_x0_list,
        "f_x1": f_x1_list,
        "f_x2": f_x2_list,
        "f_x3": f_x3_list,
        "error": error_list,
    }
    df_tabla = pd.DataFrame(listas)
    return {
        "df": df_tabla,
        "optimo": x3,
        "f_opt": f_x3,
        "iter": iteracion,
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



if __name__ == "__main__":
    X0     = 7.0    # Primer punto inicial
    X1     = 7.5   # Segundo punto inicial (debe tener f(x1) < f(x0) y f(x1) < f(x2))
    X2     = 8.0   # Tercer punto inicial
    TOL    = 1e-6   # Tolerancia del error relativo (%)
    MAX_IT = 100     # Número máximo de iteraciones

    print("\nFunción: f(x) = 2*sin(x) - x**2/10")
    print(f"Puntos iniciales: x0={X0}, x1={X1}, x2={X2}")
    print(f"  f(x0)={func(X0):.4f}, f(x1)={func(X1):.4f}, f(x2)={func(X2):.4f}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    resultado = interpolacion_cuadratica(X0, X1, X2, error=TOL, max_iter=MAX_IT)

    optimo = resultado["optimo"]
    f_opt  = resultado["f_opt"]
    n_it   = resultado["iter"]

    print(f"\nÓptimo aproximado : {optimo:.10f}")
    print(f"f(óptimo)         : {f_opt:.10f}")
    print(f"Iteraciones       : {n_it}")

    mostrar_tabla(resultado["df"])
    # graficar(f, resultado, X0, X2)