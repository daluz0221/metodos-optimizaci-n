# Optimización (UDEA — semestre 6)

Material de curso: scripts de optimización en Python y una aplicación web Django que integra varios métodos.

## Requisitos previos

- **Python 3.10 o superior** (Django 5 lo exige).
- **Git** (opcional, si clonas el repositorio).

## Obtener el código

**Con Git:**

```bash
git clone <URL-de-tu-repositorio>.git
cd optimizacion
```

**Sin Git:** descarga el ZIP del repositorio, descomprímelo y entra en la carpeta `optimizacion` (la que contiene este `README.md`).

## Entorno virtual e instalación de dependencias

Se recomienda un entorno virtual por proyecto para no mezclar paquetes con el Python del sistema.

Desde la **raíz del repositorio** (donde está este archivo):

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r metodos\metodos\requirements.txt
```

**Windows (cmd):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r metodos\metodos\requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r metodos/metodos/requirements.txt
```

Las dependencias declaradas son: Django, NumPy, pandas, Matplotlib y SymPy (versiones mínimas en el archivo `requirements.txt`).


## Uso en local

### 1. Scripts Python (raíz del repo)

Con el entorno virtual **activado**, sitúate en la raíz del repositorio y ejecuta el script que quieras, por ejemplo:

```bash
python multimdimendiconal1.py
python interpolacion_cuadrada.py
python newton.py
python newton_raphson.py
```

Otros `.py` en la misma carpeta se ejecutan del mismo modo. Muchos generan gráficas con Matplotlib (ventanas o guardado según el código).

### 2. Aplicación web Django

El proyecto Django vive en `metodos/metodos/` (ahí está `manage.py`).

Con el entorno virtual **activado**:

**Windows:**

```powershell
cd metodos\metodos
python manage.py migrate
python manage.py runserver
```

**Linux / macOS:**

```bash
cd metodos/metodos
python manage.py migrate
python manage.py runserver
```

Abre en el navegador: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

Para detener el servidor: `Ctrl+C` en la terminal.

## Estructura resumida

| Ruta | Contenido |
|------|-----------|
| Raíz (`optimizacion/`) | Scripts `.py` de métodos numéricos y visualización |
| `metodos/metodos/` | Proyecto Django (`manage.py`, `requirements.txt`, app `optimizacion_app`) |

La configuración de Django referencia la carpeta raíz `optimizacion` para importar los módulos de los métodos; por eso conviene ejecutar `runserver` desde `metodos/metodos/` sin mover esa jerarquía de carpetas.

## Problemas frecuentes

- **`python` no se reconoce:** prueba `py -3` (Windows) o `python3` (Linux/macOS).
- **Error al instalar paquetes:** actualiza pip (`pip install --upgrade pip`) y vuelve a ejecutar `pip install -r ...`.
- **Puerto 8000 ocupado:** `python manage.py runserver 8001` y entra a [http://127.0.0.1:8001/](http://127.0.0.1:8001/).
