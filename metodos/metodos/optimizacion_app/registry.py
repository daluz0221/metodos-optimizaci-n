"""
Catálogo de métodos importados desde la carpeta optimización (sin *_ia).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class Categoria(str, Enum):
    RAICES = "raices"
    OPTIMOS = "optimos"


@dataclass(frozen=True)
class MetodoDef:
    id: str
    titulo: str
    descripcion: str
    categoria: Categoria
    modulo: str  # nombre del .py sin ruta
    ejecutar: Callable[..., dict[str, Any]]


def _import_modulo(nombre: str):
    return __import__(nombre, fromlist=["*"])


def _construir_registro() -> dict[str, MetodoDef]:
    biseccion = _import_modulo("biseccion")
    falsa_posicion = _import_modulo("falsa_posicion")
    interpolacion = _import_modulo("interpolacion_cuadrada")
    newton_opt = _import_modulo("newton")
    newton_raices = _import_modulo("newton_raphson")
    razon = _import_modulo("razon_dorada")
    multi = _import_modulo("multimdimendiconal1")

    return {
        "biseccion": MetodoDef(
            id="biseccion",
            titulo="Bisección",
            descripcion="Intervalo [xl, xu] con cambio de signo en f(x).",
            categoria=Categoria.RAICES,
            modulo="biseccion.py",
            ejecutar=lambda **kw: biseccion.biseccion(
                kw["xu"], kw["xl"], error=kw["error"], max_iter=int(kw["max_iter"])
            ),
        ),
        "falsa_posicion": MetodoDef(
            id="falsa_posicion",
            titulo="Falsa posición",
            descripcion="Regula falsi sobre un intervalo con cambio de signo.",
            categoria=Categoria.RAICES,
            modulo="falsa_posicion.py",
            ejecutar=lambda **kw: falsa_posicion.falsa_posicion(
                kw["xu"], kw["xl"], error=kw["error"], max_iter=int(kw["max_iter"])
            ),
        ),
        "newton_raphson": MetodoDef(
            id="newton_raphson",
            titulo="Newton–Raphson (raíces)",
            descripcion="f(x) y f′(x) definidas en el código; parte de x₀.",
            categoria=Categoria.RAICES,
            modulo="newton_raphson.py",
            ejecutar=lambda **kw: newton_raices.newton(
                kw["x0"], tol=kw["tol"], max_iter=int(kw["max_iter"])
            ),
        ),
        "newton_optimizacion": MetodoDef(
            id="newton_optimizacion",
            titulo="Newton (optimización 1D)",
            descripcion="Usa f, f′ y f″; encuentra un punto estacionario.",
            categoria=Categoria.OPTIMOS,
            modulo="newton.py",
            ejecutar=lambda **kw: newton_opt.newton(
                kw["x0"], tol=kw["tol"], max_iter=int(kw["max_iter"])
            ),
        ),
        "interpolacion_cuadrada": MetodoDef(
            id="interpolacion_cuadrada",
            titulo="Interpolación cuadrática sucesiva",
            descripcion="Tres puntos iniciales x₀ < x₁ < x₂.",
            categoria=Categoria.OPTIMOS,
            modulo="interpolacion_cuadrada.py",
            ejecutar=lambda **kw: interpolacion.interpolacion_cuadratica(
                kw["x0"],
                kw["x1"],
                kw["x2"],
                error=kw["error"],
                max_iter=int(kw["max_iter"]),
            ),
        ),
        "razon_dorada": MetodoDef(
            id="razon_dorada",
            titulo="Razón áurea",
            descripcion="Unimodal en [xl, xu]; mínimo o máximo.",
            categoria=Categoria.OPTIMOS,
            modulo="razon_dorada.py",
            ejecutar=lambda **kw: razon.razon_dorada(
                kw["xu"],
                kw["xl"],
                error=kw["error"],
                max_iter=int(kw["max_iter"]),
                buscar=kw["buscar"],
            ),
        ),
        "busqueda_aleatoria": MetodoDef(
            id="busqueda_aleatoria",
            titulo="Búsqueda aleatoria (2D)",
            descripcion="Muestreo aleatorio en el rectángulo dado (función en código).",
            categoria=Categoria.OPTIMOS,
            modulo="multimdimendiconal1.py",
            ejecutar=lambda **kw: multi.busqueda_aleatoria(
                [kw["x_min"], kw["x_max"]],
                [kw["y_min"], kw["y_max"]],
                n_intentos=int(kw["n_intentos"]),
                maximizar=kw["maximizar"],
            ),
        ),
    }


METODOS: dict[str, MetodoDef] = _construir_registro()
