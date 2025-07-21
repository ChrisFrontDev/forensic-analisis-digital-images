# ID Tampering Detection - Inference Guide

This guide explains how to run inference with the ID tampering detection system. The system provides a REST API for detecting tampering in digital ID documents using multiple detection methods.

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation & Setup](#installation--setup)
- [Running Methods](#running-methods)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Advanced Usage](#advanced-usage)

## 🚀 Quick Start

### Option 1: Test Without Server (Recommended for Testing)

```bash
# Run the comprehensive test suite
python test_inference.py
```

This will test all functionality using FastAPI's TestClient without needing to start a server.

### Option 2: Start API Server

```bash
# Start the FastAPI server
python run_server.py

# In another terminal, test the API
python test_with_client.py
```

## 🛠️ Installation & Setup

### Prerequisites

```bash
# Install required dependencies
pip install fastapi uvicorn pillow numpy opencv-python requests

# Or install from requirements.txt if available
pip install -r requirements.txt
```

### Project Structure

```
├── src/
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   └── routes/
│   │       └── detection.py     # Detection endpoints
│   ├── models/                  # Data models
│   ├── processing/              # Image processing pipeline
│   └── detection_engines/       # Detection algorithms
├── tests/                       # Test files
├── run_server.py               # Server startup script
├── test_inference.py           # Comprehensive test script
├── test_with_client.py         # Client test with requests
└── test_with_curl.sh           # cURL test script
```

## 🎯 Running Methods

### Method 1: FastAPI TestClient (No Server Required)

**Best for:** Development, testing, CI/CD

```bash
python test_inference.py
```

**Advantages:**
- No need to start a separate server
- Fast execution
- Comprehensive testing
- Works in any environment

### Method 2: Full API Server

**Best for:** Production, integration testing, interactive use

```bash
# Terminal 1: Start server
python run_server.py

# Terminal 2: Test with Python client
python test_with_client.py

# Or test with cURL
./test_with_curl.sh
```

**Server will be available at:**
- API: `http://localhost:8000`
- Documentation: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### Method 3: cURL Commands

**Best for:** Command line testing, scripting

```bash
# Start server first
python run_server.py

# Basic detection
curl -X POST "http://localhost:8000/detect" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@your_image.jpg"

# Advanced detection with parameters
curl -X POST "http://localhost:8000/detect" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@your_image.jpg" \
  -F "methods=error_level_analysis,statistical_analysis" \
  -F "confidence_threshold=0.7" \
  -F "include_regions=true" \
  -F "include_method_details=true"
```

### Method 4: Interactive API Documentation

**Best for:** Exploring the API, manual testing

```bash
# Start server
python run_server.py

# Open browser to http://localhost:8000/docs
# Use the Swagger UI to test endpoints interactively
```

## 📚 API Reference

### Endpoint: `POST /detect`

Detects tampering in a single image file.

#### Request Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `image` | File | Yes | - | Image file (JPEG, PNG, JPG) |
| `methods` | String | No | All methods | Comma-separated detection methods |
| `confidence_threshold` | Float | No | 0.5 | Confidence threshold (0.0-1.0) |
| `include_regions` | Boolean | No | true | Include detected regions |
| `include_method_details` | Boolean | No | true | Include method scores |

#### Available Detection Methods

- `error_level_analysis` - JPEG compression artifact detection
- `metadata_analysis` - EXIF and file metadata analysis
- `statistical_analysis` - Statistical pixel analysis
- `copy_move_detection` - Copy-paste region detection
- `prnu_analysis` - Photo Response Non-Uniformity analysis
- `wavelet_analysis` - Frequency domain analysis
- `resampling_detection` - Image resampling detection
- `jpeg_ghost_detection` - JPEG compression ghost detection
- `lighting_analysis` - Lighting consistency analysis
- `cfa_analysis` - Color Filter Array analysis

#### Response Format

```json
{
  "success": true,
  "result": {
    "image_id": "image.jpg",
    "is_tampered": false,
    "overall_confidence": 0.85,
    "tampering_type": "none",
    "tampering_probability": 0.15,
    "method_scores": [
      {
        "method": "error_level_analysis",
        "confidence": 0.8,
        "tampering_probability": 0.2,
        "processing_time": 0.1,
        "detected_regions": [],
        "additional_info": {}
      }
    ],
    "processing_time": 0.5,
    "timestamp": "2024-01-01T12:00:00Z",
    "detected_regions": [],
    "confidence_breakdown": {}
  },
  "processing_info": {
    "processing_time": 0.5,
    "methods_used": ["error_level_analysis"],
    "image_size": "300x200",
    "file_size": 1024
  }
}
```

#### Error Response

```json
{
  "success": false,
  "error": "Error description",
  "processing_info": {
    "processing_time": 0.1
  }
}
```

### Other Endpoints

- `GET /` - Root endpoint with API info
- `GET /health` - Health check
- `GET /health/check` - Detailed health status
- `GET /monitoring/stats` - Processing statistics
- `POST /detect/batch` - Batch processing (multiple images)

## 💡 Examples

### Example 1: Basic Detection

```python
import requests

# Upload image for detection
with open('id_document.jpg', 'rb') as f:
    files = {'image': f}
    response = requests.post('http://localhost:8000/detect', files=files)

result = response.json()
print(f"Is tampered: {result['result']['is_tampered']}")
print(f"Confidence: {result['result']['overall_confidence']:.3f}")
```

### Example 2: Specific Methods Only

```python
import requests

with open('id_document.jpg', 'rb') as f:
    files = {'image': f}
    data = {
        'methods': 'error_level_analysis,copy_move_detection',
        'confidence_threshold': 0.7
    }
    response = requests.post('http://localhost:8000/detect', files=files, data=data)

result = response.json()
for score in result['result']['method_scores']:
    print(f"{score['method']}: {score['confidence']:.3f}")
```

### Example 3: cURL with All Parameters

```bash
curl -X POST "http://localhost:8000/detect" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@suspicious_id.jpg" \
  -F "methods=error_level_analysis,statistical_analysis,metadata_analysis" \
  -F "confidence_threshold=0.6" \
  -F "include_regions=true" \
  -F "include_method_details=true" \
  | python -m json.tool
```

### Example 4: Batch Processing

```python
import requests

files = [
    ('images', ('id1.jpg', open('id1.jpg', 'rb'), 'image/jpeg')),
    ('images', ('id2.jpg', open('id2.jpg', 'rb'), 'image/jpeg'))
]

data = {
    'methods': 'error_level_analysis,copy_move_detection',
    'max_concurrent': 2
}

response = requests.post('http://localhost:8000/detect/batch', files=files, data=data)
result = response.json()

print(f"Processed: {result['processed_images']}/{result['total_images']}")
for i, detection_result in enumerate(result['results']):
    print(f"Image {i+1}: {'Tampered' if detection_result['result']['is_tampered'] else 'Valid'}")
```

## 🔧 Troubleshooting

### Common Issues

#### 1. "Feature extractor not available"

**Cause:** ML models are not loaded in the test environment.

**Solutions:**
- This is expected behavior in test mode
- For production, ensure ML models are properly trained and loaded
- The API structure is working correctly

#### 2. "Server is not running"

**Cause:** FastAPI server is not started.

**Solutions:**
```bash
# Start the server
python run_server.py

# Check if server is running
curl http://localhost:8000/
```

#### 3. "Connection refused"

**Cause:** Server is not accessible or wrong port.

**Solutions:**
- Check if server is running on correct port (default: 8000)
- Verify firewall settings
- Try different port in configuration

#### 4. "Invalid file format"

**Cause:** Unsupported image format.

**Solutions:**
- Use supported formats: JPEG, PNG, JPG
- Check file is not corrupted
- Verify content-type header

#### 5. "File too large"

**Cause:** Image file exceeds size limit (10MB default).

**Solutions:**
- Resize image before upload
- Compress image
- Adjust size limits in configuration

### Debug Mode

Enable debug mode for detailed error information:

```python
# In src/config/settings.py
DEBUG = True
```

### Logging

Check logs for detailed error information:

```bash
# Server logs will show detailed processing information
python run_server.py
```

## 🚀 Advanced Usage

### Custom Configuration

Create a configuration file to customize behavior:

```python
# config.py
API_HOST = "0.0.0.0"
API_PORT = 8000
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB
CONFIDENCE_THRESHOLD = 0.5
DETECTION_METHODS = [
    "error_level_analysis",
    "statistical_analysis",
    "copy_move_detection"
]
```

### Production Deployment

For production deployment:

```bash
# Install production server
pip install gunicorn

# Run with Gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker src.api.main:app --bind 0.0.0.0:8000

# Or with Docker
docker build -t tampering-detector .
docker run -p 8000:8000 tampering-detector
```

### Performance Optimization

- Use batch processing for multiple images
- Adjust `max_concurrent` parameter for parallel processing
- Enable only necessary detection methods
- Use appropriate confidence thresholds

### Integration Examples

#### Flask Integration

```python
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

@app.route('/check_document', methods=['POST'])
def check_document():
    file = request.files['document']
    
    # Forward to tampering detection API
    files = {'image': (file.filename, file.stream, file.content_type)}
    response = requests.post('http://localhost:8000/detect', files=files)
    
    return jsonify(response.json())
```

#### Django Integration

```python
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import requests

@csrf_exempt
def detect_tampering(request):
    if request.method == 'POST':
        uploaded_file = request.FILES['image']
        
        files = {'image': (uploaded_file.name, uploaded_file.read(), uploaded_file.content_type)}
        response = requests.post('http://localhost:8000/detect', files=files)
        
        return JsonResponse(response.json())
```

## 📊 Monitoring and Statistics

### Health Check

```bash
curl http://localhost:8000/health/check
```

### Processing Statistics

```bash
curl http://localhost:8000/monitoring/stats
```

### Reset Statistics

```bash
curl -X POST http://localhost:8000/monitoring/stats/reset
```

## 🔒 Security Considerations

- Validate file types and sizes
- Implement rate limiting
- Use HTTPS in production
- Sanitize file names
- Monitor for malicious uploads
- Implement authentication if needed

## 📝 Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific endpoint tests
python -m pytest tests/test_detection_endpoint.py -v

# Run inference tests
python test_inference.py
```

## 🤝 Contributing

To contribute to the inference system:

1. Add new detection methods in `src/detection_engines/`
2. Update API models in `src/models/`
3. Add tests in `tests/`
4. Update this documentation

## 📞 Support

For issues and questions:

- Check the troubleshooting section
- Review server logs
- Test with the provided test scripts
- Verify API documentation at `/docs`

---

**Last Updated:** January 2024  
**Version:** 1.0.0  
**API Version:** 1.0.0