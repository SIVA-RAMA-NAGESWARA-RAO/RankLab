# CPU-friendly serving image: LSA embeddings avoid a large Torch runtime on the free instance.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY data data
COPY src src
COPY reports reports

# Train the same LambdaRank pipeline with the lightweight LSA embedding fallback.
RUN python -m src.pipeline --embedder lsa --no-ablation --reports-dir /tmp/reports

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s \
  CMD python -c 'import os,urllib.request; urllib.request.urlopen("http://localhost:"+os.getenv("PORT","8000")+"/health",timeout=4)'
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
