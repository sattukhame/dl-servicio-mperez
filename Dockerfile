# Imagen liviana con Python 3.12, solo CPU
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dependencias (se instalan primero para aprovechar la caché de Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Código de la API y modelo optimizado
COPY app/ app/
COPY model/flores.tflite model/clases.json model/

# 3) Buena práctica de seguridad: no ejecutar como administrador (root)
RUN useradd --create-home api && mkdir -p logs && chown -R api /app
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
