"""Pruebas unitarias de la API: /health y /predict."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

RAIZ = Path(__file__).resolve().parent.parent
CLASES = json.loads((RAIZ / "model" / "clases.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:  # el "with" ejecuta el inicio de la API (carga del modelo)
        yield c


def foto_jpg():
    """Toma una foto real del set de validación y la convierte a JPG."""
    x = np.load(RAIZ / "tests" / "data" / "val_small.npz")["x"][0]
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format="JPEG")
    return buf.getvalue()


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json() == {"estado": "ok", "modelo_cargado": True}


def test_predict_devuelve_una_flor_valida(cliente):
    r = cliente.post("/predict", files={"archivo": ("flor.jpg", foto_jpg(), "image/jpeg")})
    assert r.status_code == 200
    datos = r.json()
    assert datos["clase"] in CLASES
    assert 0 <= datos["confianza"] <= 1
    assert abs(sum(datos["probabilidades"].values()) - 1) < 0.01
    assert datos["tiempo_ms"] < 300  # requisito del cliente


def test_predict_rechaza_archivo_que_no_es_imagen(cliente):
    r = cliente.post("/predict", files={"archivo": ("notas.txt", b"hola", "text/plain")})
    assert r.status_code == 415


def test_predict_rechaza_imagen_corrupta(cliente):
    r = cliente.post("/predict", files={"archivo": ("rota.jpg", b"esto no es una imagen", "image/jpeg")})
    assert r.status_code == 400


def test_predict_rechaza_archivo_muy_grande(cliente):
    grande = b"0" * (5 * 1024 * 1024 + 10)
    r = cliente.post("/predict", files={"archivo": ("grande.jpg", grande, "image/jpeg")})
    assert r.status_code == 413
