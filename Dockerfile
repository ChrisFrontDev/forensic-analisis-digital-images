FROM nvidia/cuda:12.0.1-runtime-ubuntu22.04

# Set timezone to avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    libopencv-dev \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

# Set working directory
WORKDIR /app

# Copy application code
COPY . .

# Install Python dependencies
RUN pip install -e .
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Expose port
EXPOSE 8000

# Run the application (development server with auto-reload)
CMD ["python", "run_server.py"] 