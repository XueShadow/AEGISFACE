FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY backend/app ./app
COPY backend/scripts ./scripts
COPY models/face-anti-spoofing-main/assets ./models/face-anti-spoofing-main/assets
# Fetch the YuNet detector (MIT) and, unless disabled, the MiniFASNet PAD weights (Apache-2.0).
# Every file is checked against a pinned SHA-256 (scripts/download_models.py). Build with
# `--build-arg FETCH_PAD=0` to skip the PAD weights and mount your own at /app/weights instead.
ARG FETCH_PAD=1
RUN mkdir -p weights && python scripts/download_models.py $( [ "$FETCH_PAD" = "1" ] && echo --pad )
RUN useradd --system --no-create-home aegis && mkdir -p /data && chown -R aegis /data
USER aegis
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
