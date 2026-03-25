from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_float(v: Any) -> float:
    if v is None:
        return float("nan")
    try:
        return float(np.asarray(v, dtype=float).item())
    except (TypeError, ValueError):
        return float("nan")


def _scalar_f(f, x: float) -> float:
    return _to_float(f(x))


def grafico_funcion_1d(
    f,
    *,
    xmin: float,
    xmax: float,
    raiz_x: float | None = None,
    titulo: str = "f(x)",
    n: int = 512,
) -> str:
    xs = np.linspace(xmin, xmax, n)
    ys = np.array([_scalar_f(f, float(x)) for x in xs])
    fig, ax = plt.subplots(figsize=(11, 6), dpi=140)
    ax.plot(xs, ys, color="#2563eb", linewidth=2.2, label="f(x)")
    ax.axhline(0, color="#94a3b8", linewidth=1, linestyle="--")
    if raiz_x is not None and np.isfinite(raiz_x):
        ax.axvline(raiz_x, color="#dc2626", linewidth=1.2, linestyle="--", label="Raíz aprox.")
        ax.scatter([raiz_x], [_scalar_f(f, raiz_x)], color="#dc2626", s=48, zorder=5)
    ax.set_title(titulo, fontsize=13)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax.tick_params(axis="both", labelsize=10)
    ax.margins(x=0.02, y=0.12)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def grafico_funcion_1d_opt(
    f,
    *,
    xmin: float,
    xmax: float,
    xopt: float | None = None,
    titulo: str = "f(x)",
    n: int = 512,
) -> str:
    xs = np.linspace(xmin, xmax, n)
    ys = np.array([_scalar_f(f, float(x)) for x in xs])
    fig, ax = plt.subplots(figsize=(11, 6), dpi=140)
    ax.plot(xs, ys, color="#2563eb", linewidth=2.2, label="f(x)")
    if xopt is not None and np.isfinite(xopt):
        ax.axvline(xopt, color="#dc2626", linewidth=1.2, linestyle="--", label="Óptimo aprox.")
        ax.scatter([xopt], [_scalar_f(f, xopt)], color="#dc2626", s=48, zorder=5)
    ax.set_title(titulo, fontsize=13)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax.tick_params(axis="both", labelsize=10)
    ax.margins(x=0.02, y=0.12)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def grafico_funcion_2d_contorno(
    f_vec,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    xopt: float | None,
    yopt: float | None,
    titulo: str = "f(x, y)",
) -> str:
    gx = np.linspace(x_min, x_max, 120)
    gy = np.linspace(y_min, y_max, 120)
    X, Y = np.meshgrid(gx, gy)
    Z = np.vectorize(lambda a, b: _float2(f_vec(a, b)))(X, Y)
    fig, ax = plt.subplots(figsize=(9, 7), dpi=140)
    cs = ax.contourf(X, Y, Z, levels=35, cmap="viridis", alpha=0.9)
    ax.contour(X, Y, Z, levels=15, colors="k", linewidths=0.35, alpha=0.45)
    plt.colorbar(cs, ax=ax, label="f(x, y)")
    if xopt is not None and yopt is not None and np.isfinite(xopt) and np.isfinite(yopt):
        ax.scatter([xopt], [yopt], c="red", s=120, zorder=6, marker="*", edgecolors="white", linewidths=0.4)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(titulo)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _float2(v) -> float:
    return _to_float(v)


def grafico_error(serie: list[float | None], titulo: str = "Error por iteración") -> str | None:
    ys = []
    for i, e in enumerate(serie):
        if e is None:
            continue
        fe = _to_float(e)
        if np.isfinite(fe):
            ys.append((i, fe))
    if len(ys) < 1:
        return None
    xs, yv = zip(*ys)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.plot(xs, yv, color="#b45309", linewidth=1.8, marker="o", markersize=3)
    ax.set_title(titulo)
    ax.set_xlabel("Índice de iteración")
    ax.set_ylabel("Error")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def importar_func_plot(metodo_id: str):
    """Devuelve (tipo, callable) donde tipo es '1d'|'2d'."""
    if metodo_id == "busqueda_aleatoria":
        m = __import__("multimdimendiconal1", fromlist=["f_vec"])
        return "2d", m.f_vec

    modname = {
        "biseccion": "biseccion",
        "falsa_posicion": "falsa_posicion",
        "newton_raphson": "newton_raphson",
        "newton_optimizacion": "newton",
        "interpolacion_cuadrada": "interpolacion_cuadrada",
        "razon_dorada": "razon_dorada",
    }[metodo_id]
    m = __import__(modname, fromlist=["func"])
    return "1d", m.func


def rango_x_desde_form(metodo_id: str, cleaned: dict) -> tuple[float, float]:
    if metodo_id in ("biseccion", "falsa_posicion", "razon_dorada"):
        a, b = float(cleaned["xl"]), float(cleaned["xu"])
        lo, hi = min(a, b), max(a, b)
        span = max(hi - lo, 1e-6)
        pad = 0.45 * span
        return lo - pad, hi + pad
    if metodo_id == "newton_raphson":
        x0 = float(cleaned["x0"])
        return x0 - 8.0, x0 + 8.0
    if metodo_id == "newton_optimizacion":
        x0 = float(cleaned["x0"])
        return x0 - 8.0, x0 + 8.0
    if metodo_id == "interpolacion_cuadrada":
        pts = [float(cleaned["x0"]), float(cleaned["x1"]), float(cleaned["x2"])]
        lo, hi = min(pts), max(pts)
        span = max(hi - lo, 1e-6)
        pad = 0.5 * span
        return lo - pad, hi + pad
    return -1.0, 1.0
