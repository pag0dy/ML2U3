"""API de scoring de fraude en tiempo real (Unidad 3, bloque 7).

Ejecutar desde la raíz del repositorio:  uvicorn src.api:app --port 8000

Recibe una transacción, valida su esquema y devuelve la probabilidad de fraude, la alerta según el
umbral de la U2 y la versión del modelo. Cada predicción se registra en un archivo de auditoría
(JSON por línea) con un identificador, la versión y la huella del modelo, sin guardar las variables
V1-V28 ni datos personales; solo `Amount`, que sirve para el monitoreo de deriva.
"""

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.fraude import COLUMNAS, RAIZ_REPO
from src.operacion import cargar_pipeline

RUTA_LOG = Path(os.getenv('LOG_PREDICCIONES', RAIZ_REPO / 'logs' / 'predicciones_log.jsonl'))

# Una transacción: Time y Amount no negativos; V1-V28 reales. No se aceptan NaN, infinitos ni campos extra.
Transaccion = create_model(
    'Transaccion',
    __config__=ConfigDict(extra='forbid'),
    **{c: (float, Field(..., ge=0, allow_inf_nan=False) if c in ('Time', 'Amount')
           else Field(..., allow_inf_nan=False)) for c in COLUMNAS},
)


class Prediccion(BaseModel):
    id_prediccion: str
    probabilidad_fraude: float
    alerta: bool
    umbral: float
    version_modelo: str
    huella_modelo: str


def _huella(sha256_artefactos):
    """Huella corta del conjunto de artefactos: identifica qué modelo produjo cada predicción."""
    texto = '|'.join(f'{nombre}:{sha}' for nombre, sha in sorted(sha256_artefactos.items()))
    return hashlib.sha256(texto.encode()).hexdigest()[:16]


def crear_app(cargador=cargar_pipeline, ruta_log=None):
    """Crea la aplicación. Si el modelo no se puede cargar, el servicio arranca y responde 503."""
    ruta_log = Path(ruta_log) if ruta_log is not None else RUTA_LOG
    try:
        servicio = cargador()
        huella = _huella(servicio['sha256'])
    except Exception as error:  # el servicio arranca, pero /health y /predict informan 503
        logging.error('No se pudo cargar el modelo: %s', error)
        servicio, huella = None, None
    candado = threading.Lock()
    app = FastAPI(title='Scoring de fraude', version='1.0.0')

    @app.get('/health')
    def health():
        if servicio is None:
            raise HTTPException(status_code=503, detail='Modelo no disponible')
        return {'status': 'ok', 'version_modelo': servicio['version'], 'huella_modelo': huella}

    @app.post('/predict', response_model=Prediccion)
    def predict(tx: Transaccion):
        if servicio is None:
            raise HTTPException(status_code=503, detail='Modelo no disponible')
        inicio = time.perf_counter()
        try:
            p = float(servicio['pipeline'].predict_proba(pd.DataFrame([tx.model_dump()]))[0, 1])
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=422, detail=str(error))
        salida = Prediccion(
            id_prediccion=str(uuid.uuid4()), probabilidad_fraude=p, alerta=p >= servicio['umbral'],
            umbral=servicio['umbral'], version_modelo=servicio['version'], huella_modelo=huella)
        registro = {**salida.model_dump(), 'ts': time.time(), 'Amount': tx.Amount,
                    'latencia_ms': 1000 * (time.perf_counter() - inicio)}
        with candado:
            ruta_log.parent.mkdir(parents=True, exist_ok=True)
            with ruta_log.open('a', encoding='utf-8') as archivo:
                archivo.write(json.dumps(registro) + '\n')
        return salida

    return app


app = crear_app()
