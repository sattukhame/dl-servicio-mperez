"""Carga el modelo TensorFlow Lite y hace predicciones."""
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image

try:  # motor liviano (LiteRT), el que usa el contenedor
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # respaldo si solo está instalado TensorFlow (p. ej. en Colab)
    from tensorflow.lite import Interpreter

CARPETA_MODELO = Path(__file__).resolve().parent.parent / "model"
TAMANO = (160, 160)


class ClasificadorFlores:
    def __init__(self, ruta_modelo=None, ruta_clases=None):
        ruta_modelo = Path(ruta_modelo or CARPETA_MODELO / "flores.tflite")
        ruta_clases = Path(ruta_clases or CARPETA_MODELO / "clases.json")
        self.clases = json.loads(ruta_clases.read_text(encoding="utf-8"))
        self.interprete = Interpreter(model_path=str(ruta_modelo), num_threads=2)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]["index"]
        self.salida = self.interprete.get_output_details()[0]["index"]
        self._candado = threading.Lock()  # el intérprete no se puede usar en paralelo

    @staticmethod
    def preparar(imagen: Image.Image) -> np.ndarray:
        """Convierte cualquier foto a un arreglo 1x160x160x3 (la normalización está dentro del modelo)."""
        imagen = imagen.convert("RGB").resize(TAMANO)
        return np.asarray(imagen, dtype=np.float32)[np.newaxis, ...]

    def probabilidades(self, lote: np.ndarray) -> np.ndarray:
        with self._candado:
            self.interprete.set_tensor(self.entrada, lote.astype(np.float32))
            self.interprete.invoke()
            return self.interprete.get_tensor(self.salida)[0]

    def predecir(self, imagen: Image.Image) -> dict:
        probs = self.probabilidades(self.preparar(imagen))
        i = int(np.argmax(probs))
        return {
            "clase": self.clases[i],
            "confianza": round(float(probs[i]), 4),
            "probabilidades": {c: round(float(p), 4) for c, p in zip(self.clases, probs)},
        }
