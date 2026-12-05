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

## Orden de ejecución

1. `notebooks/00_reproduccion_u2.ipynb`: reconstruye el modelo de la U2, verifica sus métricas y guarda
   en `artefactos/` el modelo (`modelo_final.joblib`), los índices de la partición
   (`indices_particion.npz`) y la metadata (`metadata.json`). **Ejecútalo primero**: los demás notebooks
   cargan esos artefactos.
2. Los notebooks de cada bloque (`notebooks/01_...ipynb`, etc.). Cada uno empieza así:

```python
import sys; sys.path.append('..')
from src.fraude import cargar_datos, particionar, obtener_conjuntos, cargar_artefactos
df = cargar_datos(); X_fit, y_fit, X_cal, y_cal, X_dec, y_dec, X_test, y_test = obtener_conjuntos(df, particionar(df))
art = cargar_artefactos()
```

Las pruebas se ejecutan con `pytest` desde la raíz del repositorio (no requieren el CSV).

## Estructura

```
src/fraude.py        funciones compartidas (datos, partición, modelo, costos, artefactos)
notebooks/           un notebook por bloque
artefactos/          modelo serializado, índices y metadata (generados, no se versionan)
tests/               pruebas con pytest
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
