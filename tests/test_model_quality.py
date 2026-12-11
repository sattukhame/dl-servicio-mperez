"""Prueba de calidad del modelo: falla si el accuracy en un set de validación pequeño
cae bajo el umbral definido en el plan de acción (criterios de aceptación)."""
from pathlib import Path

import numpy as np

from app.modelo import ClasificadorFlores

UMBRAL_ACCURACY = 0.95  # criterio de aceptación del plan: accuracy >= 85 %
DATOS = Path(__file__).resolve().parent / "data" / "val_small.npz"


def test_accuracy_sobre_el_umbral():
    datos = np.load(DATOS)
    x, y = datos["x"], datos["y"]
    modelo = ClasificadorFlores()
    predicciones = np.array([np.argmax(modelo.probabilidades(img[np.newaxis])) for img in x])
    accuracy = float(np.mean(predicciones == y))
    print(f"Accuracy en {len(y)} imágenes de validación: {accuracy:.2%} (umbral {UMBRAL_ACCURACY:.0%})")
    assert accuracy >= UMBRAL_ACCURACY, f"El modelo bajó del umbral: {accuracy:.2%} < {UMBRAL_ACCURACY:.0%}"
