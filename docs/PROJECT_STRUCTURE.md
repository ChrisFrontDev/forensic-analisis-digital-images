# ID Tampering Detector - Project Structure

## Directory Structure

```
forensic-analisis-digital-images/
├── src/
│   ├── __init__.py
│   ├── api/                    # FastAPI components
│   │   └── __init__.py
│   ├── config/                 # Configuration management
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── detection_engines/      # Detection algorithms
│   │   ├── __init__.py
│   │   ├── ml/                 # Machine learning engines
│   │   │   └── __init__.py
│   │   └── traditional/        # Traditional forensics engines
│   │       └── __init__.py
│   ├── models/                 # Data models and schemas
│   │   └── __init__.py
│   ├── training/               # Model training components
│   │   └── __init__.py
│   └── utils/                  # Utility functions
│       └── __init__.py
├── dataset/                    # Training and test datasets
│   ├── fraudes/               # Tampered images
│   └── valids/                # Valid images
├── logs/                      # Application logs (created automatically)
├── models/                    # Trained model storage (created automatically)
├── main.py                    # Application entry point
├── pyproject.toml            # Project dependencies and configuration
├── .env.example              # Environment variables template
└── README.md                 # Project documentation
```

## Key Components

### Configuration System
- **settings.py**: Centralized configuration management using Pydantic
- **Environment Variables**: Configurable via .env file
- **Settings Categories**: API, Model, Forensics, Training, Logging

### Dependencies
- **FastAPI**: REST API framework
- **OpenCV**: Image processing and computer vision
- **PyTorch**: Deep learning framework
- **scikit-learn**: Traditional machine learning
- **Pillow**: Image manipulation
- **Pydantic**: Data validation and settings management

### Development Setup
1. Copy `.env.example` to `.env` and configure as needed
2. Install dependencies: `pip install -e .`
3. Run application: `python main.py`