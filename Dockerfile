FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8080

CMD ["python3", "-m", "ferrite_coerc_eq", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/ferrite_coerc.db"]
