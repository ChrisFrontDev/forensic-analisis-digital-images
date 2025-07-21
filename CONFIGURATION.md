# Configuration Guide - ID Tampering Detection System

This guide explains all configuration options available for the ID tampering detection system.

## 📋 Environment Variables

The system uses environment variables for configuration. Copy `.env.example` to `.env` and modify as needed:

```bash
cp .env.example .env
```

## 🔧 Configuration Sections

### API Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `API_HOST` | string | `0.0.0.0` | Host address for the API server |
| `API_PORT` | integer | `8000` | Port number for the API server |
| `DEBUG` | boolean | `false` | Enable debug mode (shows detailed errors) |
| `MAX_FILE_SIZE` | integer | `10485760` | Maximum file size in bytes (10MB) |
| `CONFIDENCE_THRESHOLD` | float | `0.5` | Default confidence threshold for detection |

### Security Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `CORS_ORIGINS` | string | `*` | Comma-separated list of allowed CORS origins |
| `ALLOWED_HOSTS` | string | `*` | Comma-separated list of allowed hosts |

**Examples:**
```bash
# Production security settings
CORS_ORIGINS=https://yourdomain.com,https://app.yourdomain.com
ALLOWED_HOSTS=yourdomain.com,app.yourdomain.com,localhost
```

### Model Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `CNN_MODEL_PATH` | string | `None` | Path to the CNN model file |
| `ML_MODEL_PATH` | string | `None` | Path to the traditional ML model file |
| `CNN_BATCH_SIZE` | integer | `32` | Batch size for CNN inference |
| `FEATURE_TIMEOUT` | integer | `30` | Timeout for feature extraction (seconds) |

**Examples:**
```bash
# Model paths
CNN_MODEL_PATH=models/cnn_tampering_detector.pth
ML_MODEL_PATH=models/random_forest_classifier.pkl
```

### Forensics Engine Configuration

#### Error Level Analysis (ELA)
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `ELA_QUALITY` | integer | `90` | JPEG quality for ELA compression |
| `ELA_SCALE` | integer | `10` | Scale factor for ELA visualization |

#### Statistical Analysis
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `STAT_WINDOW_SIZE` | integer | `8` | Window size for statistical analysis |
| `STAT_THRESHOLD` | float | `0.1` | Threshold for statistical anomaly detection |

#### Lighting Analysis
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `LIGHTING_WINDOW_SIZE` | integer | `16` | Window size for lighting analysis |
| `LIGHTING_THRESHOLD` | float | `0.15` | Threshold for lighting inconsistency |

#### Copy-Move Detection
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SIFT_FEATURES` | integer | `1000` | Number of SIFT features to extract |
| `MATCH_THRESHOLD` | float | `0.7` | Threshold for feature matching |

#### Metadata Analysis
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `CHECK_EXIF` | boolean | `true` | Enable EXIF metadata checking |
| `CHECK_TIMESTAMPS` | boolean | `true` | Enable timestamp consistency checking |

#### CFA Analysis
| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `CFA_BLOCK_SIZE` | integer | `64` | Block size for CFA pattern analysis |
| `CFA_THRESHOLD` | float | `0.15` | Threshold for CFA anomaly detection |

### Training Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `DATASET_PATH` | string | `dataset` | Path to the training dataset |
| `TRAIN_SPLIT` | float | `0.7` | Training data split ratio |
| `VAL_SPLIT` | float | `0.2` | Validation data split ratio |
| `TEST_SPLIT` | float | `0.1` | Test data split ratio |
| `EPOCHS` | integer | `100` | Number of training epochs |
| `LEARNING_RATE` | float | `0.001` | Learning rate for training |
| `BATCH_SIZE` | integer | `32` | Batch size for training |
| `EARLY_STOPPING_PATIENCE` | integer | `10` | Early stopping patience |
| `MODEL_SAVE_PATH` | string | `models` | Directory to save trained models |
| `CHECKPOINT_FREQ` | integer | `10` | Frequency of model checkpoints |

### Logging Configuration

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `LOG_LEVEL` | string | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |
| `LOG_FILE` | string | `None` | Path to log file (None = console only) |
| `LOG_FORMAT` | string | `%(asctime)s - %(name)s - %(levelname)s - %(message)s` | Log message format |
| `ENABLE_AUDIT_LOG` | boolean | `true` | Enable audit logging |
| `AUDIT_LOG_FILE` | string | `logs/audit.log` | Path to audit log file |

## 🏗️ Configuration Examples

### Development Environment

```bash
# .env for development
API_HOST=127.0.0.1
API_PORT=8000
DEBUG=true
MAX_FILE_SIZE=10485760
CONFIDENCE_THRESHOLD=0.5

# Security (permissive for development)
CORS_ORIGINS=*
ALLOWED_HOSTS=*

# Models (optional for development)
CNN_MODEL_PATH=
ML_MODEL_PATH=

# Logging
LOG_LEVEL=DEBUG
LOG_FILE=logs/dev.log
ENABLE_AUDIT_LOG=true
AUDIT_LOG_FILE=logs/audit_dev.log
```

### Production Environment

```bash
# .env for production
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
MAX_FILE_SIZE=10485760
CONFIDENCE_THRESHOLD=0.6

# Security (restrictive for production)
CORS_ORIGINS=https://yourdomain.com,https://api.yourdomain.com
ALLOWED_HOSTS=yourdomain.com,api.yourdomain.com

# Models (required for production)
CNN_MODEL_PATH=models/production_cnn_model.pth
ML_MODEL_PATH=models/production_ml_model.pkl
CNN_BATCH_SIZE=16
FEATURE_TIMEOUT=60

# Enhanced forensics settings
ELA_QUALITY=95
STAT_THRESHOLD=0.08
LIGHTING_THRESHOLD=0.12
MATCH_THRESHOLD=0.75

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/production.log
ENABLE_AUDIT_LOG=true
AUDIT_LOG_FILE=logs/audit_production.log
```

### High-Performance Environment

```bash
# .env for high-performance setup
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
MAX_FILE_SIZE=52428800  # 50MB
CONFIDENCE_THRESHOLD=0.5

# Models with larger batch sizes
CNN_BATCH_SIZE=64
FEATURE_TIMEOUT=120

# Optimized forensics settings
SIFT_FEATURES=2000
STAT_WINDOW_SIZE=16
LIGHTING_WINDOW_SIZE=32
CFA_BLOCK_SIZE=128

# Training settings for large datasets
BATCH_SIZE=64
EPOCHS=200
EARLY_STOPPING_PATIENCE=20
```

## 🔒 Security Best Practices

### Production Security Settings

```bash
# Restrict CORS origins
CORS_ORIGINS=https://yourdomain.com,https://app.yourdomain.com

# Restrict allowed hosts
ALLOWED_HOSTS=yourdomain.com,app.yourdomain.com

# Disable debug mode
DEBUG=false

# Set appropriate file size limits
MAX_FILE_SIZE=10485760  # 10MB for most use cases

# Use INFO or WARNING log level
LOG_LEVEL=INFO
```

### Environment-Specific Files

Create separate environment files:

```bash
# Development
.env.development

# Staging
.env.staging

# Production
.env.production
```

Load the appropriate file:

```bash
# Load specific environment
cp .env.production .env
python run_server.py
```

## 🧪 Testing Configuration

### Test Environment

```bash
# .env.test
API_HOST=127.0.0.1
API_PORT=8001
DEBUG=true
MAX_FILE_SIZE=1048576  # 1MB for faster tests
CONFIDENCE_THRESHOLD=0.5

# Disable external dependencies
CNN_MODEL_PATH=
ML_MODEL_PATH=

# Fast forensics settings
FEATURE_TIMEOUT=10
SIFT_FEATURES=100
STAT_WINDOW_SIZE=4

# Test logging
LOG_LEVEL=DEBUG
LOG_FILE=logs/test.log
ENABLE_AUDIT_LOG=false
```

## 📊 Monitoring Configuration

### Logging Levels

- `DEBUG`: Detailed information for debugging
- `INFO`: General information about system operation
- `WARNING`: Warning messages for potential issues
- `ERROR`: Error messages for failures

### Log Format Options

```bash
# Detailed format
LOG_FORMAT=%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s

# Simple format
LOG_FORMAT=%(levelname)s: %(message)s

# JSON format (for log aggregation)
LOG_FORMAT={"timestamp": "%(asctime)s", "level": "%(levelname)s", "message": "%(message)s"}
```

## 🔧 Advanced Configuration

### Custom Configuration Class

You can extend the configuration by modifying `src/config/settings.py`:

```python
class CustomSettings(BaseSettings):
    """Custom configuration settings."""
    
    custom_feature: str = Field(default="default_value", env="CUSTOM_FEATURE")
    custom_threshold: float = Field(default=0.5, env="CUSTOM_THRESHOLD")
    
    class Config:
        env_file = ".env"
```

### Runtime Configuration

Some settings can be overridden at runtime:

```python
from src.config.settings import get_settings

settings = get_settings()
settings.api.debug = True  # Override debug mode
settings.forensics.confidence_threshold = 0.8  # Override threshold
```

## 🚨 Troubleshooting Configuration

### Common Issues

1. **Environment variables not loaded**
   - Check `.env` file exists in project root
   - Verify variable names match exactly
   - Restart the application after changes

2. **Invalid boolean values**
   - Use `true`/`false` (lowercase)
   - Not `True`/`False` or `1`/`0`

3. **Path issues**
   - Use absolute paths or paths relative to project root
   - Ensure directories exist
   - Check file permissions

4. **Type conversion errors**
   - Ensure numeric values are valid
   - Check float format (use `.` not `,`)
   - Verify list formats are comma-separated

### Validation

Test your configuration:

```python
from src.config.settings import get_settings

settings = get_settings()
print(settings.get_all_settings())
```

### Environment Variable Precedence

1. Environment variables (highest priority)
2. `.env` file
3. Default values (lowest priority)

## 📝 Configuration Checklist

### Development Setup
- [ ] Copy `.env.example` to `.env`
- [ ] Set `DEBUG=true`
- [ ] Configure appropriate log level
- [ ] Set permissive CORS/hosts for testing

### Production Setup
- [ ] Set `DEBUG=false`
- [ ] Configure restrictive CORS origins
- [ ] Set appropriate allowed hosts
- [ ] Configure model paths
- [ ] Set up proper logging
- [ ] Enable audit logging
- [ ] Set appropriate file size limits
- [ ] Configure security settings

### Performance Tuning
- [ ] Adjust batch sizes based on hardware
- [ ] Configure timeouts appropriately
- [ ] Optimize forensics engine settings
- [ ] Set appropriate confidence thresholds
- [ ] Configure concurrent processing limits

---

**Need Help?** Check the main [README.md](README.md) or [INFERENCE_GUIDE.md](INFERENCE_GUIDE.md) for more information.