

"""

Método de Bisección (Corte Binario)
====================================
Encuentra la raíz de una función continua f(x) en el intervalo [a, b],
donde f(a) y f(b) tienen signos opuestos.

"""



import numpy as np
import pandas as pd
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt



def func(x):
    return 3*x**2 - 120*x + 100




def biseccion(xu, xl, error=1e-2,  max_iter=100):

    if func(xu) * func(xl) > 0:
        raise ValueError("La función no cambia de signo en el intervalo")

    iters = []
    xu_list = []
    xl_list = []
    xr_list = []
    f_xu_list = []
    f_xl_list = []
    f_xr_list = []
    f_xl_xr_list = []
    errores = []

    
    for iteracion in range(max_iter):
        xr = (xu + xl) / 2

        new_error = abs(xu) - abs(xl)
        iters.append(iteracion)
        xu_list.append(xu)
        xl_list.append(xl)
        xr_list.append(xr)
        f_xu_list.append(func(xu))
        f_xl_list.append(func(xl))
        f_xr_list.append(func(xr))
        f_xl_xr_list.append(func(xu) * func(xr))
        errores.append(new_error)

        if new_error < error:
            break


        if func(xr) * func(xu) < 0:
            xl = xr
        elif func(xr) * func(xu) > 0:
            xu = xr
        elif func(xr) * func(xu) == 0:
           break

    
    listas = {
        "iteraciones": iters,
        "xu": xu_list,
        "xl": xl_list,
        "xr": xr_list,
        "f(xu)": f_xu_list,
        "f(xl)": f_xl_list,
        "f(xr)": f_xr_list,
        "f(xu)f(xr)": f_xl_xr_list,
        "errores": errores,
    }

    df = pd.DataFrame(listas)

    return {
        "raiz": xr_list[-1],
        "iteraciones": len(iters),
        "df": df,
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

    # Usar formato de tabla seguro para consola Windows (cp1252 no soporta Unicode de fancy_grid)
    try:
        from tabulate import tabulate
        tablefmt = "fancy_grid" if (enc.lower().startswith("utf")) else "grid"
        floatfmt = ".8f"
        tabla_str = tabulate(df, headers="keys", tablefmt=tablefmt, floatfmt=floatfmt, showindex=False)
        # Separador decimal coma (formato europeo)
        tabla_str = tabla_str.replace(".", ",")
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE BISECCION")
        print("=" * 80)
        print(tabla_str)
    except ImportError:
        print("\n" + "=" * 80)
        print("  TABLA DE ITERACIONES - METODO DE BISECCION")
        print("=" * 80)
        out = df.to_string(index=False)
        print(out.replace(".", ","))

    print("=" * 80)
    



# ──────────────────────────────────────────────────────────────────────────────
# BLOQUE PRINCIPAL — configura aquí los parámetros del problema
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # ── Parámetros configurables ───────────────────────────────────────────
    A       = 45.0     # Extremo inferior del intervalo
    B       = 35.0     # Extremo superior del intervalo
    MAX_IT  = 30     # Número máximo de iteraciones
    error   = 1e-4   # Tolerancia del error relativo (%)

    print(f"\nFunción: f(x) = 3x² - 120x + 100")
    print(f"Intervalo inicial: [{A}, {B}]")
    print(f"Máx. iteraciones: {MAX_IT}")

    # ── Ejecutar el método ─────────────────────────────────────────────────
    try:
        resultado = biseccion( A, B, error=error, max_iter=MAX_IT)
    except ValueError as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    raiz = resultado["raiz"]
    n_it = resultado["iteraciones"]

    print(f"\nRaíz aproximada : {raiz:.10f}")
    print(f"f(raíz)         : {func(raiz):.2e}")
    print(f"Iteraciones     : {n_it}")

    # ── Mostrar tabla ──────────────────────────────────────────────────────
    mostrar_tabla(resultado["df"])

    # ── Mostrar gráficas ───────────────────────────────────────────────────
    # graficar(f, resultado, A, B)