# Clasificador de flores: del modelo al servicio

Proyecto para la evaluación "Del modelo al servicio" de Machine Learning (TIEL26), INACAP.

Millaray Pérez López

Servicio que recibe la foto de una flor y responde qué flor es: margarita, diente de león, rosa, girasol o tulipán. El caso es una florería de la Región de Coquimbo que quiere ordenar su inventario y su catálogo. El cliente pide que responda en menos de 300 ms por petición en un equipo modesto (solo CPU, máximo 4 GB de RAM).

## Cómo funciona

1. Entrené MobileNetV2 con transfer learning sobre el dataset `tf_flowers` (`notebooks/01_baseline.ipynb`).
2. Lo convertí a TensorFlow Lite con cuantización de rango dinámico, que guarda los pesos en 8 bits (`notebooks/02_optimizacion.ipynb`).
3. El modelo optimizado (`model/flores.tflite`) se sirve con una API hecha en FastAPI (`app/`).
4. La API corre dentro de un contenedor Docker, en modo local.
5. Cada push a GitHub ejecuta el pipeline de CI: revisión del código, pruebas de la API, prueba de calidad del modelo y construcción de la imagen Docker.

## Estructura

```
├── .github/workflows/ci.yml     pipeline de integración continua
├── app/main.py                  API: /health y /predict
├── app/modelo.py                carga del modelo TFLite y predicción
├── model/                       modelo optimizado (flores.tflite) y nombres de las clases
├── notebooks/                   01_baseline y 02_optimizacion
├── scripts/benchmark.py         mide latencia p50/p95, throughput y RAM
├── tests/test_api.py            pruebas de la API
├── tests/test_model_quality.py  falla si el accuracy baja del 85 %
├── tests/data/val_small.npz     300 imágenes de validación para la prueba de calidad
├── demo/                        fotos de ejemplo para probar la API
├── Dockerfile
├── requirements.txt             dependencias del servicio
└── requirements-dev.txt         dependencias para pruebas
```

## Levantar el servicio con Docker (local)

Requisito: tener Docker Desktop abierto.

```bash
git clone https://github.com/sattukhame/dl-servicio-mperez.git
cd dl-servicio-mperez
docker build -t flores-api .
docker run -d -p 8000:8000 --name flores flores-api
```

Después abrir http://localhost:8000/docs en el navegador. Ahí se puede probar `/predict`: se elige `POST /predict`, luego "Try it out", se sube una foto y se presiona "Execute". La respuesta trae la flor, la confianza y el tiempo de respuesta (`tiempo_ms`).

Desde la terminal también se puede probar así:

```bash
curl http://localhost:8000/health
curl -F "archivo=@demo/rosa_2.jpg;type=image/jpeg" http://localhost:8000/predict
```

Para ver el registro de cada petición con su tiempo: `docker logs flores`. Para detenerlo: `docker stop flores` y `docker rm flores`.

Desde cero, el servicio queda funcionando en menos de 10 minutos. Lo que más demora es la primera construcción de la imagen.

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Indica si el servicio está arriba y si el modelo está cargado |
| POST | `/predict` | Recibe una foto (campo `archivo`) y devuelve la flor, la confianza, las probabilidades y el tiempo en ms |

Ejemplo de respuesta:

```json
{"clase": "rosa", "confianza": 0.94, "probabilidades": {"rosa": 0.94, "tulipán": 0.04, "...": 0.0}, "tiempo_ms": 18.2}
```

Seguridad básica: solo se aceptan imágenes JPG, PNG o WEBP de hasta 5 MB, se valida que la imagen se pueda abrir, el contenedor no corre como administrador y el repositorio no guarda credenciales.

## Pruebas y CI

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

El pipeline (`.github/workflows/ci.yml`) corre en cada push y pull request:

1. Lint del código con ruff.
2. Pruebas de la API con pytest (`/health`, `/predict`, archivo que no es imagen, imagen corrupta y archivo muy grande).
3. Prueba de calidad: falla si el accuracy en `tests/data/val_small.npz` baja del 85 %.
4. Construcción de la imagen Docker. Después levanta el contenedor y le hace una petición real.

## Medición de velocidad

```bash
# modelo solo (100 peticiones, CPU)
python scripts/benchmark.py --modelo model/flores.tflite --imagenes bench.npz
# API completa (con el contenedor corriendo)
python scripts/benchmark.py --url http://localhost:8000 --foto demo/rosa_2.jpg
```

Los resultados del antes y después están en `metricas_optimizacion.json` y en el notebook `02_optimizacion.ipynb`.

## Uso de IA

Usé Claude (Anthropic) como apoyo para escribir el código, las pruebas y la documentación. Revisé y ejecuté todo, y puedo explicar cada parte.
