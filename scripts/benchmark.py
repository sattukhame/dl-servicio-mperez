"""Mide latencia p50/p95, throughput y RAM de un modelo (.keras o .tflite) en CPU.

Uso:
    python scripts/benchmark.py --modelo model/flores.tflite --imagenes bench.npz
    python scripts/benchmark.py --url http://localhost:8000 --foto demo/rosa.jpg   (mide la API)
"""
import argparse
import json
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # forzar CPU: mismo hardware para ambos modelos
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import psutil  # noqa: E402


def cargar(ruta):
    if ruta.endswith(".tflite"):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
        it = Interpreter(model_path=ruta, num_threads=2)
        it.allocate_tensors()
        ent, sal = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

        def inferir(x):
            it.set_tensor(ent, x)
            it.invoke()
            return it.get_tensor(sal)
        return inferir
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    modelo = tf.keras.models.load_model(ruta)
    f = tf.function(lambda x: modelo(x, training=False))
    return lambda x: f(x).numpy()


def medir_modelo(ruta, imagenes, n):
    t0 = time.perf_counter()
    inferir = cargar(ruta)
    x0 = imagenes[:1].astype(np.float32)
    inferir(x0)  # primera petición (arranque en frío)
    arranque_ms = (time.perf_counter() - t0) * 1000
    for _ in range(10):  # calentamiento
        inferir(x0)
    tiempos = []
    for i in range(n):
        x = imagenes[i % len(imagenes)][np.newaxis].astype(np.float32)
        t = time.perf_counter()
        inferir(x)
        tiempos.append((time.perf_counter() - t) * 1000)
    return tiempos, arranque_ms


def medir_api(url, foto, n):
    import httpx
    from pathlib import Path
    datos = Path(foto).read_bytes()
    tipo = "image/png" if foto.lower().endswith(".png") else "image/jpeg"
    tiempos = []
    with httpx.Client(timeout=30) as c:
        c.get(f"{url}/health")
        for _ in range(n):
            t = time.perf_counter()
            r = c.post(f"{url}/predict", files={"archivo": (os.path.basename(foto), datos, tipo)})
            r.raise_for_status()
            tiempos.append((time.perf_counter() - t) * 1000)
    return tiempos, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modelo")
    p.add_argument("--imagenes", default="bench.npz")
    p.add_argument("--url")
    p.add_argument("--foto")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args()

    if a.url:
        tiempos, arranque = medir_api(a.url, a.foto, a.n)
        nombre = a.url
    else:
        imgs = np.load(a.imagenes)["x"]
        tiempos, arranque = medir_modelo(a.modelo, imgs, a.n)
        nombre = a.modelo

    r = {
        "modelo": nombre,
        "peticiones": len(tiempos),
        "latencia_p50_ms": round(float(np.percentile(tiempos, 50)), 2),
        "latencia_p95_ms": round(float(np.percentile(tiempos, 95)), 2),
        "throughput_pet_s": round(1000 / float(np.mean(tiempos)), 1),
        "arranque_frio_ms": round(arranque, 1) if arranque else None,
        # en modo API la RAM del servicio se mide con "docker stats", no desde este script
        "ram_mb": None if a.url else round(psutil.Process().memory_info().rss / 1024**2, 1),
        "tamano_mb": round(os.path.getsize(a.modelo) / 1024**2, 2) if a.modelo else None,
    }
    print(json.dumps(r, ensure_ascii=False))
