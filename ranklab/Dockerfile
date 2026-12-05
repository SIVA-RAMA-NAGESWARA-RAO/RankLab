# RankLab: trains at build time (deterministic, ~2-3 min on 4 CPUs) so the container starts instantly.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf TOKENIZERS_PARALLELISM=false

# libgomp: LightGBM's OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-sbert.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-sbert.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY data/__init__.py data/generate.py data/
COPY src src
COPY reports reports

# data -> embeddings -> train -> eval. Writes data/*.jsonl and artifacts/ (model + cached embeddings)
RUN python -m src.pipeline --reports-dir /tmp/reports

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if b'ok' in urllib.request.urlopen('http://localhost:8000/health').read() else 1)"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
