# ID Tampering Detection - Quick Start Guide

## 🚀 Get Started in 30 Seconds

### 1. Test the API (No Server Required)
```bash
python test_inference.py
```

### 2. Start the Server
```bash
python run_server.py
```

### 3. Test with Your Image
```bash
# Replace 'your_image.jpg' with your image file
curl -X POST "http://localhost:8000/detect" \
  -F "image=@your_image.jpg"
```

## 📋 Common Commands

### Start Server
```bash
python run_server.py
# Server available at: http://localhost:8000
# API docs at: http://localhost:8000/docs
```

### Test with Python
```bash
python test_with_client.py
```

### Test with cURL
```bash
./test_with_curl.sh
```

### Health Check
```bash
curl http://localhost:8000/health/check
```

## 🎯 Basic Detection Examples

### Simple Detection
```bash
curl -X POST "http://localhost:8000/detect" \
  -F "image=@document.jpg"
```

### Advanced Detection
```bash
curl -X POST "http://localhost:8000/detect" \
  -F "image=@document.jpg" \
  -F "methods=error_level_analysis,copy_move_detection" \
  -F "confidence_threshold=0.7"
```

### Python Example
```python
import requests

with open('document.jpg', 'rb') as f:
    files = {'image': f}
    response = requests.post('http://localhost:8000/detect', files=files)
    
result = response.json()
print(f"Tampered: {result['result']['is_tampered']}")
print(f"Confidence: {result['result']['overall_confidence']:.3f}")
```

## 🔧 Available Detection Methods

- `error_level_analysis` - JPEG artifacts
- `metadata_analysis` - EXIF data analysis  
- `statistical_analysis` - Pixel statistics
- `copy_move_detection` - Copy-paste detection
- `prnu_analysis` - Camera fingerprinting
- `wavelet_analysis` - Frequency analysis
- `resampling_detection` - Resampling artifacts
- `jpeg_ghost_detection` - Compression ghosts
- `lighting_analysis` - Light consistency
- `cfa_analysis` - Color filter patterns

## 📊 Response Format

```json
{
  "success": true,
  "result": {
    "is_tampered": false,
    "overall_confidence": 0.85,
    "tampering_type": "none",
    "tampering_probability": 0.15,
    "processing_time": 0.5
  }
}
```

## ⚠️ Important Notes

- **Models Not Loaded**: In test environment, you'll see "Feature extractor not available" - this is expected
- **Supported Formats**: JPEG, PNG, JPG only
- **File Size Limit**: 10MB maximum
- **API Documentation**: Available at `http://localhost:8000/docs` when server is running

## 🆘 Troubleshooting

| Problem | Solution |
|---------|----------|
| "Server not running" | Run `python run_server.py` |
| "Feature extractor not available" | Expected in test mode |
| "Invalid file format" | Use JPEG, PNG, or JPG |
| "File too large" | Reduce image size < 10MB |

## 📚 Full Documentation

For complete documentation, see [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md)

---

**Need Help?** Check the full guide or run `python test_inference.py` for a comprehensive test.