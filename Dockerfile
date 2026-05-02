# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Variables de entorno para Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/cache/huggingface

WORKDIR /app

# Instalar dependencias del sistema mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python primero (capa cacheable)
COPY requirements.txt .
# PyTorch CPU debe instalarse antes que el resto (sin index CUDA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el código fuente
COPY config/ config/
COPY src/    src/

# Crear directorios de datos, logs y caché HuggingFace
RUN mkdir -p data/raw data/processed logs cache/huggingface src/models

# Usuario no root para mayor seguridad
RUN useradd --create-home agent
RUN chown -R agent:agent /app
USER agent

# Comando por defecto: modo signal (puede sobreescribirse en docker-compose)
ENTRYPOINT ["python", "-m", "src.main"]
CMD ["signal"]
