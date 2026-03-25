
"""
Método para encontrar el punto óptimo de una función

"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sympy as sp



_x     = sp.Symbol("x")
_expr  = 2*sp.sin(_x) - _x**2/10   # Expresión simbólica de f(x)
_dexpr  = sp.diff(_expr,  _x)      # f'(x)  con SymPy
_ddexpr = sp.diff(_dexpr, _x)      # f''(x) con SymPy

def func(x):
    """Función objetivo. Modifica la expresión _expr."""
    return float(_expr.subs(_x, x))

def dfunc(x):
    """Primera derivada f'(x), obtenida simbólicamente con SymPy."""
    return float(_dexpr.subs(_x, x))

def ddfunc(x):
    """Segunda derivada f''(x), obtenida simbólicamente con SymPy."""
    return float(_ddexpr.subs(_x, x))

def newton(x0, tol=1e-6, max_iter=100):
    

    iteraciones = []
    x_list = []
    f_list = []
    d_list = []
    dd_list = []
    errores = []
    
    new_error = None
    x_ante = x0
    for i in range(max_iter):
       
        f = func(x_ante)
        d = dfunc(x_ante)
        dd = ddfunc(x_ante)
        iteraciones.append(i)
        x_list.append(x_ante)
        f_list.append(f)
        d_list.append(d)
        dd_list.append(dd)
        errores.append(new_error)
        
        x_sig = x_ante - (d / dd)
        new_error = abs(x_sig - x_ante)
        x_ante = x_sig
        # print(f"x_sig: {x_sig}, f: {f}, d: {d}, dd: {dd}, new_error: {new_error}")

        # if i == 3:
        #     break;

        if new_error < tol:
            break
    


    listas = {
        "iteraciones": iteraciones,
        "x": x_list,
        "f": f_list,
        "df": d_list,
        "ddf": dd_list,
        "errores": errores,
    }
    df = pd.DataFrame(listas)


    return {
        "raiz": x_list[-1],
        "iteraciones": len(iteraciones),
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
        print("  TABLA DE ITERACIONES - METODO DE NEWTON (OPTIMIZACION)")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE NEWTON (OPTIMIZACION)")
        print("=" * 80)
        out = df.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 80)








if __name__ == "__main__":
    X0     = 6   # Estimación inicial de la raíz
    TOL    = 1e-6   # Tolerancia del error relativo (%)
    MAX_IT = 50     # Número máximo de iteraciones

   
    print(f"Estimación inicial: x0 = {X0}")
    print(f"Tolerancia: {TOL}%   |   Máx. iteraciones: {MAX_IT}")

    try:
        resultado = newton(X0, tol=TOL, max_iter=MAX_IT)
    except ZeroDivisionError as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    raiz = resultado["raiz"]
    n_it = resultado["iteraciones"]

    print(f"\nRaíz aproximada : {raiz:.10f}")
    print(f"f(raíz)         : {func(raiz):.2e}")
    print(f"Iteraciones     : {n_it}")

    mostrar_tabla(resultado["df"])
    # graficar(f, df, resultado, X0)