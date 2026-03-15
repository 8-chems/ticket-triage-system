FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl librdkafka-dev \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch (~200MB instead of ~2GB)
RUN pip install --no-cache-dir torch==2.3.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Then install everything else (torch already installed, pip skips it)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


COPY . .

EXPOSE 8001 8502

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8001/health || exit 1
