# ============================================================
# AuditMind — Dockerfile for HuggingFace Spaces (Free Tier)
# ============================================================

FROM python:3.13-slim

# Set working directory inside the container
WORKDIR /app

# Install minimal system build tools and OCR binaries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    tesseract-ocr-eng \
    ghostscript \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker caches this layer if requirements don't change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire application
COPY . .

# Create directories that the app expects at runtime
RUN mkdir -p data logs temp

# HuggingFace Spaces expects port 7860
EXPOSE 7860

# Start with 1 worker to keep RAM under control on free tier
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
