# Clasificador de flores

Proyecto para la evaluación "Del modelo al servicio" de Machine Learning (TIEL26), INACAP.
Millaray Pérez López

La idea es tomar un modelo que reconoce flores en fotos y convertirlo en un servicio que se pueda usar de verdad. El caso es una florería de Coquimbo que quiere clasificar sus fotos en 5 tipos: margarita, diente de león, rosa, girasol y tulipán. El servicio tiene que responder en menos de 300 ms usando solo CPU.

## Qué hay por ahora

Este repositorio corresponde al avance parcial. Por ahora tiene:

- `notebooks/01_baseline.ipynb`: entrenamiento del modelo base y sus métricas.
- `baseline_metrics.json`: las métricas del modelo base (accuracy, F1, tamaño, latencia en CPU y RAM).
- `requirements.txt`: librerías necesarias.

Para la entrega final faltan la optimización del modelo (TensorFlow Lite), la API con FastAPI, el Dockerfile, las pruebas y el pipeline de GitHub Actions.

## Modelo base

Usé transfer learning con MobileNetV2 (capas congeladas) sobre el dataset `tf_flowers` de TensorFlow, que tiene 3.670 fotos. Separé los datos en 70% entrenamiento, 15% validación y 15% prueba, con semilla 42.

## Cómo ejecutarlo

1. Abrir `notebooks/01_baseline.ipynb` en Google Colab.
2. Cambiar el entorno a GPU T4.
3. Ejecutar todas las celdas. El notebook descarga el dataset solo y al final guarda las métricas en `baseline_metrics.json`.

## Uso de IA

Usé Claude (Anthropic) como apoyo para el código y la documentación. Revisé y ejecuté todo el código.
