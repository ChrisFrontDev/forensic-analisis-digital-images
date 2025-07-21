# Deployment Guide - ID Tampering Detection System

This guide covers different deployment options for the ID tampering detection system.

## 🚀 Deployment Options

### 1. Development Deployment

**Best for:** Local development, testing

```bash
# Install dependencies
pip install -r requirements.txt

# Start development server
python run_server.py

# Server available at http://localhost:8000
```

### 2. Production Deployment with Gunicorn

**Best for:** Production environments

```bash
# Install production dependencies
pip install gunicorn

# Start with Gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker src.api.main:app --bind 0.0.0.0:8000

# With custom configuration
gunicorn -w 4 -k uvicorn.workers.UvicornWorker src.api.main:app \
  --bind 0.0.0.0:8000 \
  --timeout 120 \
  --max-requests 1000 \
  --max-requests-jitter 100
```

### 3. Docker Deployment

**Best for:** Containerized environments, cloud deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY run_server.py .

# Expose port
EXPOSE 8000

# Run the application
CMD ["python", "run_server.py"]
```

Build and run:

```bash
# Build Docker image
docker build -t tampering-detector .

# Run container
docker run -p 8000:8000 tampering-detector

# Run with environment variables
docker run -p 8000:8000 \
  -e API_HOST=0.0.0.0 \
  -e API_PORT=8000 \
  -e DEBUG=false \
  tampering-detector
```

### 4. Docker Compose Deployment

**Best for:** Multi-service deployments

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  tampering-detector:
    build: .
    ports:
      - "8000:8000"
    environment:
      - API_HOST=0.0.0.0
      - API_PORT=8000
      - DEBUG=false
      - MAX_FILE_SIZE=10485760
    volumes:
      - ./logs:/app/logs
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health/check"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - tampering-detector
    restart: unless-stopped
```

Run with Docker Compose:

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### 5. Kubernetes Deployment

**Best for:** Large-scale, orchestrated deployments

Create `k8s-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tampering-detector
spec:
  replicas: 3
  selector:
    matchLabels:
      app: tampering-detector
  template:
    metadata:
      labels:
        app: tampering-detector
    spec:
      containers:
      - name: tampering-detector
        image: tampering-detector:latest
        ports:
        - containerPort: 8000
        env:
        - name: API_HOST
          value: "0.0.0.0"
        - name: API_PORT
          value: "8000"
        - name: DEBUG
          value: "false"
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "1Gi"
            cpu: "500m"
        livenessProbe:
          httpGet:
            path: /health/check
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health/check
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5

---
apiVersion: v1
kind: Service
metadata:
  name: tampering-detector-service
spec:
  selector:
    app: tampering-detector
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
```

Deploy to Kubernetes:

```bash
# Apply deployment
kubectl apply -f k8s-deployment.yaml

# Check status
kubectl get pods
kubectl get services

# View logs
kubectl logs -l app=tampering-detector
```

## 🔧 Configuration

### Environment Variables

```bash
# Server configuration
export API_HOST=0.0.0.0
export API_PORT=8000
export DEBUG=false

# File processing limits
export MAX_FILE_SIZE=10485760  # 10MB
export MAX_BATCH_SIZE=50

# Processing configuration
export CONFIDENCE_THRESHOLD=0.5
export MAX_CONCURRENT_PROCESSING=5

# Security
export ALLOWED_HOSTS=localhost,127.0.0.1,yourdomain.com
export CORS_ORIGINS=http://localhost:3000,https://yourdomain.com
```

### Configuration File

Create `config/production.py`:

```python
import os

# Server settings
API_HOST = os.getenv('API_HOST', '0.0.0.0')
API_PORT = int(os.getenv('API_PORT', 8000))
DEBUG = os.getenv('DEBUG', 'false').lower() == 'true'

# File processing
MAX_FILE_SIZE = int(os.getenv('MAX_FILE_SIZE', 10 * 1024 * 1024))
MAX_BATCH_SIZE = int(os.getenv('MAX_BATCH_SIZE', 50))

# Detection settings
CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', 0.5))
MAX_CONCURRENT_PROCESSING = int(os.getenv('MAX_CONCURRENT_PROCESSING', 5))

# Security
ALLOWED_HOSTS = os.getenv('ALLOWED_HOSTS', '').split(',')
CORS_ORIGINS = os.getenv('CORS_ORIGINS', '').split(',')

# Logging
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FILE = os.getenv('LOG_FILE', 'logs/app.log')
```

## 🔒 Security Configuration

### HTTPS with Nginx

Create `nginx.conf`:

```nginx
events {
    worker_connections 1024;
}

http {
    upstream tampering_detector {
        server tampering-detector:8000;
    }

    server {
        listen 80;
        server_name yourdomain.com;
        return 301 https://$server_name$request_uri;
    }

    server {
        listen 443 ssl http2;
        server_name yourdomain.com;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;

        client_max_body_size 10M;

        location / {
            proxy_pass http://tampering_detector;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }

        location /health {
            proxy_pass http://tampering_detector/health;
            access_log off;
        }
    }
}
```

### Rate Limiting

Add rate limiting middleware:

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/detect")
@limiter.limit("10/minute")
async def detect_tampering(request: Request, ...):
    # Your endpoint code
```

## 📊 Monitoring

### Health Checks

```bash
# Basic health check
curl http://localhost:8000/health/check

# Detailed health with metrics
curl http://localhost:8000/monitoring/stats
```

### Logging Configuration

```python
import logging
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
```

### Metrics Collection

Add Prometheus metrics:

```python
from prometheus_client import Counter, Histogram, generate_latest

REQUEST_COUNT = Counter('requests_total', 'Total requests', ['method', 'endpoint'])
REQUEST_DURATION = Histogram('request_duration_seconds', 'Request duration')

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    
    REQUEST_COUNT.labels(method=request.method, endpoint=request.url.path).inc()
    REQUEST_DURATION.observe(duration)
    
    return response

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

## 🚀 Cloud Deployment

### AWS ECS

1. Create ECR repository
2. Build and push Docker image
3. Create ECS task definition
4. Deploy to ECS service

### Google Cloud Run

```bash
# Build and deploy
gcloud builds submit --tag gcr.io/PROJECT_ID/tampering-detector
gcloud run deploy --image gcr.io/PROJECT_ID/tampering-detector --platform managed
```

### Azure Container Instances

```bash
# Create resource group
az group create --name tampering-detector-rg --location eastus

# Deploy container
az container create \
  --resource-group tampering-detector-rg \
  --name tampering-detector \
  --image tampering-detector:latest \
  --ports 8000 \
  --environment-variables API_HOST=0.0.0.0 API_PORT=8000
```

## 🔧 Performance Tuning

### Gunicorn Configuration

```python
# gunicorn.conf.py
bind = "0.0.0.0:8000"
workers = 4
worker_class = "uvicorn.workers.UvicornWorker"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 100
timeout = 120
keepalive = 5
preload_app = True
```

### Resource Limits

```yaml
# Docker Compose
services:
  tampering-detector:
    deploy:
      resources:
        limits:
          cpus: '1.0'
          memory: 1G
        reservations:
          cpus: '0.5'
          memory: 512M
```

## 🧪 Testing Deployment

### Smoke Tests

```bash
# Test basic functionality
curl -f http://localhost:8000/health/check

# Test detection endpoint
curl -X POST http://localhost:8000/detect \
  -F "image=@test_image.jpg"

# Load testing
ab -n 100 -c 10 http://localhost:8000/health/check
```

### Integration Tests

```python
import requests
import pytest

def test_production_deployment():
    base_url = "https://yourdomain.com"
    
    # Test health endpoint
    response = requests.get(f"{base_url}/health/check")
    assert response.status_code == 200
    
    # Test detection endpoint
    with open("test_image.jpg", "rb") as f:
        files = {"image": f}
        response = requests.post(f"{base_url}/detect", files=files)
        assert response.status_code == 200
```

## 📋 Deployment Checklist

- [ ] Environment variables configured
- [ ] SSL certificates installed
- [ ] Health checks working
- [ ] Logging configured
- [ ] Monitoring set up
- [ ] Rate limiting enabled
- [ ] Security headers configured
- [ ] Backup strategy in place
- [ ] Load testing completed
- [ ] Documentation updated

## 🆘 Troubleshooting

### Common Issues

1. **Port already in use**: Change port or kill existing process
2. **Permission denied**: Check file permissions and user privileges
3. **Out of memory**: Increase memory limits or optimize processing
4. **SSL certificate errors**: Verify certificate paths and validity
5. **Database connection issues**: Check connection strings and network

### Debug Commands

```bash
# Check container logs
docker logs tampering-detector

# Check resource usage
docker stats tampering-detector

# Test connectivity
curl -v http://localhost:8000/health/check

# Check process status
ps aux | grep python
```

---

**Need Help?** Check the main [README.md](README.md) or [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md) for more information.