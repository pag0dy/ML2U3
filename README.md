# Detección de fraude con tarjeta de crédito — Unidad 3, Machine Learning II

Trabajo grupal de la Unidad 3 de Machine Learning II (Ingeniería en Inteligencia Artificial).
Integrantes: Hernán Bustos, Francisco Chávez, Paulina Godoy y Elías Orellana.

En la Unidad 2 se seleccionó un modelo para detectar fraude en el dataset *Credit Card Fraud Detection*
(ULB): XGBoost ponderado, calibrado con Platt y con umbral de Bayes según costos. En esta unidad **no se
mejora el modelo**: se reconstruye exactamente, se verifica frente a la U2 y luego se audita, explica,
documenta y prepara para producción.

## Requisitos

- Python 3.13 (el mismo de la U2).
- Las librerías de `requirements.txt`. Las del modelo (numpy, pandas, scikit-learn, xgboost, etc.) están
  fijadas en las versiones de la U2 para que el modelo se reproduzca exactamente.

## Instalación

Con `venv`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
```

Con conda (útil si el Python del sistema no es 3.13):

```bash
conda create -n ml2u3 python=3.13
conda activate ml2u3
pip install -r requirements.txt
nbstripout --install
```

`nbstripout --install` se ejecuta una vez por clon: borra las salidas de los notebooks al hacer commit.

## Datos

Descarga `creditcard.csv` desde Kaggle (*Credit Card Fraud Detection*, ULB) y déjalo en
`data/creditcard.csv`. También se puede indicar otra ruta con la variable de entorno `CREDITCARD_CSV`.
El archivo no se versiona (pesa 144 MB).

SHA-256 esperado (se verifica al cargar):

```
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
```

## Artefactos del modelo

`notebooks/00_reproduccion_u2.ipynb` reconstruye el modelo de la U2, verifica sus métricas y guarda en
`artefactos/`:

| Archivo | Contenido |
|---|---|
| `modelo_base.ubj` | XGBoost sin calibrar, en el formato portable de XGBoost |
| `modelo_final.joblib` | modelo calibrado (Platt), umbral, costos, columnas y versión |
| `indices_particion.npz` | índices de los conjuntos de ajuste, calibración, decisión y test |
| `metadata.json` | hiperparámetros, métricas, entorno, SHA-256 de los archivos y esquema de entrada |

**El modelo de la U2 solo se reproduce exactamente en Linux.** Con las mismas versiones de las librerías,
XGBoost entrena un modelo distinto en Windows o macOS, porque su muestreo aleatorio de filas y columnas
depende de la biblioteca estándar de C++ de cada sistema. Por eso:

- Los artefactos oficiales se generan **una vez** en Linux (por ejemplo, en Google Colab) y se comparten
  con el grupo fuera de git. Cada integrante los copia en su carpeta `artefactos/`.
- Los artefactos son portables: se cargan en cualquier sistema con `cargar_artefactos()` y dan las mismas
  predicciones.
- Si se ejecuta `00_reproduccion_u2.ipynb` fuera de Linux, la verificación frente a la U2 falla **antes**
  de guardar, así que no se sobrescriben los artefactos oficiales.

### Ejecutar `00_reproduccion_u2.ipynb` en Google Colab

1. Sube `creditcard.csv` a tu Google Drive y un zip del repositorio a Colab (`git archive -o repo.zip HEAD`).
2. En un notebook de Colab:

```python
from google.colab import drive, files
drive.mount('/content/drive')
nombre = next(iter(files.upload()))          # elige repo.zip
!mkdir -p /content/repo && unzip -oq "/content/{nombre}" -d /content/repo
!pip install -q -r /content/repo/requirements.txt
```

Las advertencias de `pip` sobre paquetes propios de Colab (`google-colab`, `numba`, etc.) no afectan al
notebook. Luego, con la ruta del CSV en tu Drive (entre comillas si tiene espacios):

```python
import os
os.environ['CREDITCARD_CSV'] = '/content/drive/MyDrive/creditcard.csv'
!cd /content/repo/notebooks && jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1200 00_reproduccion_u2.ipynb
!cd /content/repo && zip -r artefactos.zip artefactos && cp artefactos.zip /content/drive/MyDrive/
```

`nbconvert` ejecuta el notebook en un kernel nuevo, por lo que no hace falta reiniciar la sesión de Colab.

## Orden de ejecución

1. Obtén los artefactos oficiales (o genéralos en Linux con `notebooks/00_reproduccion_u2.ipynb`) y
   déjalos en `artefactos/`.
2. Los notebooks de cada bloque (`notebooks/01_...ipynb`, etc.). Cada uno empieza así:

```python
import sys; sys.path.append('..')
from src.fraude import cargar_datos, particionar, obtener_conjuntos, cargar_artefactos
df = cargar_datos(); X_fit, y_fit, X_cal, y_cal, X_dec, y_dec, X_test, y_test = obtener_conjuntos(df, particionar(df))
art = cargar_artefactos()
```

`05_etica_privacidad.ipynb` lee `resultados/bloque4_importancia_shap.csv`, así que se ejecuta después de
`04_shap_lime.ipynb`.

Para la entrega, `python scripts/unir_notebooks.py --ejecutar` une los notebooks `NN_*.ipynb` en
`notebooks/bustos_chavez_godoy_orellana_codigoU3.ipynb` (portada, índice y una sola carga de datos) y lo
ejecuta. Como incluye el bloque 1, debe ejecutarse en Linux (Colab).

Las pruebas se ejecutan con `pytest` desde la raíz del repositorio (no requieren el CSV).

## Estructura

```
src/fraude.py        funciones compartidas (datos, partición, modelo, costos, artefactos)
src/analisis_error.py segmentos de monto y hora, métricas por segmento, IC de Wilson, prueba de permutación
notebooks/           un notebook por bloque
figuras/             figuras PNG para el informe (las generan los notebooks)
resultados/          tablas CSV que respaldan las cifras del informe (las generan los notebooks)
artefactos/          modelo serializado, índices y metadata (generados, no se versionan)
scripts/unir_notebooks.py  une los notebooks de cada bloque en el notebook de entrega
tests/               pruebas con pytest
docs/                Model Card (bloque 6) y referencias con el Anexo B (bloque 11)
```

## Reparto de bloques (propuesto)

| Integrante | Bloques |
|---|---|
| Paulina Godoy | 1 Reproducción y verificación frente a U2 · 6 Model Card · 11 Referencias y Anexo B |
| Hernán Bustos | 2 Errores por segmentos · 4 SHAP y LIME · 5 Ética y privacidad |
| Francisco Chávez | 3 Interpretabilidad global y PDP/ICE · 9 Conclusiones · 10 Control de versiones y roles |
| Elías Orellana | 7 Operacionalización · 8 Monitoreo y PSI · 12 Integración final |

## Flujo de trabajo con git

- Una rama por bloque: `feat/<tema>` (por ejemplo, `feat/shap-lime`).
- Commits pequeños con prefijo y en español: `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`.
- Todo entra a `main` mediante un pull request revisado por otro integrante.
- Agrega los archivos por nombre (evita `git add .`). Nunca agregues `creditcard.csv` ni archivos de
  `artefactos/`.
- No se redefine la partición ni se modifica el modelo: el test reservado es el mismo de la U2.
