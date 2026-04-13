# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Variables de entorno para Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Instalar dependencias del sistema mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python primero (capa cacheable)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el código fuente
COPY config/ config/
COPY src/    src/

# Crear directorios de datos y logs (los datos reales se montan como volumen)
RUN mkdir -p data/raw data/processed logs

# Usuario no root para mayor seguridad
RUN useradd --create-home agent
RUN chown -R agent:agent /app
USER agent

# Comando por defecto: modo signal (puede sobreescribirse en docker-compose)
ENTRYPOINT ["python", "-m", "src.main"]
CMD ["signal"]
