FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    PORT=5000

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# The named volume declared in docker-compose.yml is created from this image
# directory, so it inherits demo:demo ownership. For a bind mount, make sure
# the host directory is writable by UID 10001.
RUN useradd --create-home --uid 10001 demo \
    && mkdir -p /data \
    && chown -R demo:demo /data
USER demo

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/healthz', timeout=2)" || exit 1

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "app.wsgi:app"]
