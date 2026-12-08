FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GEOPARK_DB_PATH=/app/data/geopark_rank.sqlite \
    GEOPARK_CONFIG_DIR=/app/configs

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data

RUN mkdir -p /app/data

COPY tests ./tests
EXPOSE 8000

CMD ["python3", "-m", "geopark_fossil_rank.server", "--host", "0.0.0.0", "--port", "8000"]
