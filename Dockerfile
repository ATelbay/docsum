# DocSum API + веб-форма. Модель в контейнере: mock (по умолчанию) или anthropic-api (ключ через переменную окружения).
# Подписочные клиенты (claude / codex CLI) используются только при локальном запуске: в образ они не входят.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY docsum ./docsum
COPY config ./config
COPY web ./web
ENV DOCSUM_DATA=/data PYTHONUNBUFFERED=1
RUN useradd --create-home docsum && mkdir /data && chown docsum /data
USER docsum
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "docsum.api:app", "--host", "0.0.0.0", "--port", "8000"]
