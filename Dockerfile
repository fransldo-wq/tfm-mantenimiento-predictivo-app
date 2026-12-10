FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

RUN useradd -m -u 1000 user

WORKDIR /app

# Dependencias del sistema (OpenMP para HistGradientBoosting y libstdc++6 para PuLP CBC)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY --chown=user:user artifacts /app/artifacts
COPY --chown=user:user backend /app/backend
COPY --chown=user:user frontend /app/frontend

USER user

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn backend.api:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
