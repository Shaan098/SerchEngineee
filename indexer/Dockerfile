FROM python:3.12-slim

WORKDIR /app

# System dependencies for PyStemmer (C extension compilation)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Copy source
COPY searchengine/ searchengine/

# Create data directory for the index
RUN mkdir -p /app/data/index /app/data/raw

EXPOSE 8000

CMD ["gunicorn", "-b", "0.0.0.0:8000", "searchengine.api.main:app"]
