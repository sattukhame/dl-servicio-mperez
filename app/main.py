"""API de clasificación de flores: endpoints /health y /predict."""
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.modelo import ClasificadorFlores

TAMANO_MAXIMO = 5 * 1024 * 1024  # 5 MB
TIPOS_PERMITIDOS = {"image/jpeg", "image/png", "image/webp"}

# Registro (log) de cada petición: en pantalla y en logs/peticiones.log
Path("logs").mkdir(exist_ok=True)
log = logging.getLogger("flores")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    formato = logging.Formatter("%(asctime)s | %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler("logs/peticiones.log", encoding="utf-8")):
        h.setFormatter(formato)
        log.addHandler(h)
estado = {}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    inicio = time.perf_counter()
    estado["modelo"] = ClasificadorFlores()  # se carga una sola vez al iniciar
    # calentamiento: la primera inferencia es lenta (prepara el motor de CPU),
    # así que se hace aquí y no en la primera petición del usuario
    estado["modelo"].probabilidades(np.zeros((1, 160, 160, 3), dtype=np.float32))
    log.info("Modelo cargado y calentado en %.0f ms", (time.perf_counter() - inicio) * 1000)
    yield
    estado.clear()


app = FastAPI(
    title="Clasificador de flores",
    description="Reconoce margarita, diente de león, rosa, girasol o tulipán en una foto.",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)


@app.get("/health")
def health():
    return {"estado": "ok", "modelo_cargado": "modelo" in estado}


@app.post("/predict")
async def predict(archivo: UploadFile = File(...)):
    inicio = time.perf_counter()
    if archivo.content_type not in TIPOS_PERMITIDOS:
        raise HTTPException(415, "El archivo debe ser una imagen JPG, PNG o WEBP.")
    datos = await archivo.read(TAMANO_MAXIMO + 1)
    if len(datos) > TAMANO_MAXIMO:
        raise HTTPException(413, "La imagen supera el máximo de 5 MB.")
    try:
        imagen = Image.open(io.BytesIO(datos))
        imagen.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "No se pudo leer la imagen.") from None

    resultado = estado["modelo"].predecir(imagen)
    resultado["tiempo_ms"] = round((time.perf_counter() - inicio) * 1000, 2)
    log.info(
        "POST /predict | archivo=%s | clase=%s | confianza=%.2f | tiempo=%.1f ms",
        archivo.filename, resultado["clase"], resultado["confianza"], resultado["tiempo_ms"],
    )
    return resultado
