# Clasificador de flores — del modelo al servicio 🌷

Proyecto de la asignatura **Machine Learning (TIEL26) · INACAP**.
Autora: Millaray Pérez López

Servicio de inferencia que reconoce el tipo de flor en una foto (margarita, diente de león, rosa, girasol o tulipán), pensado para una florería de la Región de Coquimbo. Requisito del cliente: responder en **menos de 300 ms por petición** en hardware modesto (solo CPU, ≤ 4 GB de RAM).

## Estado del proyecto

| Etapa | Estado |
|---|---|
| Investigación y plan de acción | ✅ Avance parcial |
| Modelo baseline (`notebooks/01_baseline.ipynb`) | ✅ Avance parcial |
| Optimización (TensorFlow Lite + cuantización) | ⏳ Pendiente |
| API con FastAPI (`/health`, `/predict`) | ⏳ Pendiente |
| Docker + GitHub Actions (CI) | ⏳ Pendiente |
| Despliegue | ⏳ Pendiente |

## Modelo baseline

- **Modelo:** MobileNetV2 preentrenada con ImageNet (transfer learning, capas congeladas).
- **Dataset:** [`tf_flowers`](https://www.tensorflow.org/datasets/catalog/tf_flowers), 3.670 imágenes en 5 clases, dividido 70/15/15 con semilla 42.
- **Métricas:** ver `baseline_metrics.json` (accuracy, F1 macro, tamaño, latencia p50/p95 en CPU, throughput y RAM).

### Cómo reproducirlo

1. Abrir `notebooks/01_baseline.ipynb` en Google Colab.
2. Activar GPU: *Entorno de ejecución → Cambiar tipo de entorno → T4 GPU*.
3. *Ejecutar todas*. El notebook descarga el dataset, entrena, evalúa y guarda las métricas.

## Estructura del repositorio

```
├── notebooks/01_baseline.ipynb   # entrenamiento y métricas del baseline
├── baseline_metrics.json         # métricas iniciales
├── requirements.txt
└── README.md
```

En la entrega final se agregarán `app/`, `tests/`, `scripts/`, `Dockerfile` y `.github/workflows/ci.yml`.

## Uso de IA generativa

Se utilizó Claude (Anthropic) como apoyo para estructurar el código y la documentación. Todo el código fue revisado, ejecutado y puede ser explicado por la autora.
