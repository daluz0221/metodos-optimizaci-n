from django import forms

from .registry import Categoria, METODOS


class BiseccionForm(forms.Form):
    xu = forms.FloatField(label="xᵤ (extremo superior)")
    xl = forms.FloatField(label="xₗ (extremo inferior)")
    error = forms.FloatField(label="Tolerancia", initial=1e-4, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)


class FalsaPosicionForm(forms.Form):
    xu = forms.FloatField(label="xᵤ (extremo superior)")
    xl = forms.FloatField(label="xₗ (extremo inferior)")
    error = forms.FloatField(label="Tolerancia", initial=1e-4, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)


class NewtonRaphsonForm(forms.Form):
    x0 = forms.FloatField(label="x₀ (valor inicial)")
    tol = forms.FloatField(label="Tolerancia", initial=1e-6, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)


class NewtonOptimForm(forms.Form):
    x0 = forms.FloatField(label="x₀ (valor inicial)")
    tol = forms.FloatField(label="Tolerancia", initial=1e-6, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)


class InterpolacionCuadradaForm(forms.Form):
    x0 = forms.FloatField(label="x₀")
    x1 = forms.FloatField(label="x₁")
    x2 = forms.FloatField(label="x₂")
    error = forms.FloatField(label="Tolerancia", initial=1e-6, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)


class RazonDoradaForm(forms.Form):
    xu = forms.FloatField(label="xᵤ (extremo superior)")
    xl = forms.FloatField(label="xₗ (extremo inferior)")
    error = forms.FloatField(label="Tolerancia", initial=1e-3, min_value=1e-15)
    max_iter = forms.IntegerField(label="Máximo de iteraciones", min_value=1, max_value=5000, initial=100)
    buscar = forms.ChoiceField(
        label="Objetivo",
        choices=[("min", "Mínimo"), ("max", "Máximo")],
        initial="min",
    )


class BusquedaAleatoriaForm(forms.Form):
    x_min = forms.FloatField(label="x mínimo")
    x_max = forms.FloatField(label="x máximo")
    y_min = forms.FloatField(label="y mínimo")
    y_max = forms.FloatField(label="y máximo")
    n_intentos = forms.IntegerField(label="Número de intentos", min_value=10, max_value=5000, initial=500)
    maximizar = forms.BooleanField(label="Maximizar (si no, minimizar)", required=False)

    def clean(self):
        data = super().clean()
        if not data:
            return data
        if data["x_min"] >= data["x_max"]:
            raise forms.ValidationError("x mínimo debe ser menor que x máximo.")
        if data["y_min"] >= data["y_max"]:
            raise forms.ValidationError("y mínimo debe ser menor que y máximo.")
        return data


FORMULARIOS = {
    "biseccion": BiseccionForm,
    "falsa_posicion": FalsaPosicionForm,
    "newton_raphson": NewtonRaphsonForm,
    "newton_optimizacion": NewtonOptimForm,
    "interpolacion_cuadrada": InterpolacionCuadradaForm,
    "razon_dorada": RazonDoradaForm,
    "busqueda_aleatoria": BusquedaAleatoriaForm,
}


def obtener_formulario(metodo_id: str, data=None):
    cls = FORMULARIOS.get(metodo_id)
    if cls is None:
        return None
    return cls(data) if data is not None else cls()


def metodos_por_categoria(cat: Categoria):
    return [m for m in METODOS.values() if m.categoria == cat]
