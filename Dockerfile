FROM python:3.10-slim

# Prevent python from writing pyc files to disk and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies required for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies first to leverage Docker layer caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and config
COPY src/ ./src
COPY config/ ./config
COPY run.py .
COPY setup.py .

# Install package in editable/local mode
RUN pip install -e .

# Expose API port
EXPOSE 8000

# Set entrypoint to run the serving API
CMD ["python", "run.py", "--mode", "serve"]
