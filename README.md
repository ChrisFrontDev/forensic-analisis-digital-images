# ID Tampering Detection System

A comprehensive forensic analysis system for detecting tampering in digital ID documents using both traditional computer vision techniques and modern machine learning approaches.

## 🎯 Overview

This system combines multiple detection methods to identify potential tampering in ID documents:

- **Traditional Forensic Analysis**: Error Level Analysis (ELA), statistical analysis, metadata examination, and more
- **Machine Learning Approaches**: CNN-based deep learning and feature-based traditional ML classifiers
- **Ensemble Methods**: Combining multiple detection techniques for improved accuracy

## 🚀 Features

### Traditional Detection Engines
- **Error Level Analysis (ELA)**: Detects JPEG compression inconsistencies
- **Statistical Analysis**: Identifies pixel-level anomalies and texture inconsistencies
- **Metadata Analysis**: Examines EXIF data for signs of manipulation
- **Copy-Move Detection**: Finds duplicated regions within images
- **PRNU Analysis**: Photo Response Non-Uniformity analysis
- **Wavelet Analysis**: Frequency domain tampering detection
- **Resampling Detection**: Identifies traces of image resampling
- **JPEG Ghost Detection**: Detects multiple JPEG compression artifacts
- **Lighting Analysis**: Analyzes lighting consistency across image regions
- **CFA Analysis**: Color Filter Array pattern analysis

### Machine Learning Engines
- **CNN Classifier**: Deep learning with transfer learning from pre-trained models
- **Feature-Based ML**: Traditional ML using extracted forensic features
- **Ensemble Methods**: Combines multiple models for robust detection

### Dataset Management
- **Automated Data Loading**: Handles fraud/valid image datasets
- **Forensics-Aware Data Augmentation**: Expands training data while preserving tampering evidence
- **Stratified Splitting**: Maintains class balance across train/validation/test sets
- **Cross-Validation**: K-fold validation for robust model evaluation

### 🔬 Forensics-Aware Data Augmentation

**Critical Insight**: Traditional data augmentation techniques (blur, noise, brightness/contrast changes) can actually **mask tampering artifacts** and hurt detection performance.

Our implementation includes two augmentation modes:

#### ✅ **Forensics-Safe Augmentation** (Default)
- **Crop & Resize**: High-quality resampling that maintains statistical properties
- **Avoids**: Horizontal flipping (affects text/directional artifacts), rotation, blur, noise, color changes, brightness/contrast adjustments

**Ultra-Conservative Approach**: Only uses cropping and resizing to preserve all forensic evidence including:
- Text readability and orientation
- Directional tampering artifacts  
- PRNU sensor noise patterns
- Lighting direction analysis

#### ⚠️ **Traditional Augmentation** (Optional)
- Standard computer vision augmentations
- May reduce forensic detection accuracy
- Use only for comparison or non-forensic applications

```python
# Forensics-safe augmentation (recommended)
augmentation = DataAugmentation(forensics_safe=True)

# CNN with forensics-safe augmentation
config = TrainingConfig(forensics_safe_augmentation=True)
```

## 📦 Installation

### Prerequisites
- Python 3.12+
- Required system libraries for image processing

### Setup

#### Using uv (Recommended)
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone <repository-url>
cd forensic-analisis-digital-images

# Create virtual environment and install dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Unix/macOS
# or
.venv\Scripts\activate     # On Windows

# Install in development mode
uv pip install -e .

# Or install with development dependencies
uv pip install -e ".[dev]"
```

#### Using pip (Alternative)
```bash
# Clone the repository
git clone <repository-url>
cd forensic-analisis-digital-images

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Unix/macOS
# or
.venv\Scripts\activate     # On Windows

# Install dependencies
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Dependencies
- **Computer Vision**: OpenCV, scikit-image, PIL
- **Machine Learning**: scikit-learn, PyTorch, torchvision
- **Data Processing**: NumPy, pandas, scipy
- **Web Framework**: FastAPI, uvicorn
- **Utilities**: pydantic, aiofiles

## 🏗️ Project Structure

```
forensic-analisis-digital-images/
├── src/
│   ├── detection_engines/
│   │   ├── traditional/          # Traditional forensic methods
│   │   │   ├── ela_detector.py
│   │   │   ├── statistical_detector.py
│   │   │   ├── metadata_detector.py
│   │   │   └── ...
│   │   └── ml/                   # Machine learning methods
│   │       ├── dataset_manager.py
│   │       ├── cnn_classifier.py
│   │       └── feature_based_classifier.py
│   ├── models/                   # Data models
│   ├── config/                   # Configuration
│   └── utils/                    # Utilities
├── dataset/                      # Training data
│   ├── fraudes/                  # Tampered images
│   └── valids/                   # Authentic images
├── tests/                        # Test suite
├── models/                       # Trained models
└── scripts/                      # Training scripts
```

## 🔧 Usage

### Quick Start

#### 1. Dataset Analysis
```python
from src.detection_engines.ml.dataset_manager import DatasetManager

# Analyze your dataset
manager = DatasetManager()
stats = manager.get_dataset_statistics()
print(f"Total images: {stats.total_samples}")
print(f"Class distribution: {stats.class_distribution}")

# Generate detailed report
report = manager.generate_dataset_report("dataset_report.txt")
```

#### 2. Traditional Forensic Analysis
```python
from src.detection_engines.traditional.ela_detector import ErrorLevelAnalyzer
from src.detection_engines.traditional.statistical_detector import StatisticalAnalyzer

# ELA Analysis
ela = ErrorLevelAnalyzer()
ela_result = ela.analyze("path/to/image.jpg")
print(f"ELA Confidence: {ela_result.confidence}")
print(f"Tampering Probability: {ela_result.tampering_probability}")

# Statistical Analysis
stats = StatisticalAnalyzer()
stats_result = stats.analyze("path/to/image.jpg")
```

#### 3. CNN-Based Classification
```python
from src.detection_engines.ml.cnn_classifier import CNNClassifier, TrainingConfig
from src.detection_engines.ml.dataset_manager import DatasetManager

# Prepare data
manager = DatasetManager()
split = manager.create_stratified_split()

# Configure and train CNN
config = TrainingConfig(
    model_name="resnet50",
    num_epochs=20,
    batch_size=16
)

classifier = CNNClassifier(config)
history = classifier.train(
    split.train_paths, split.train_labels,
    split.val_paths, split.val_labels
)

# Make predictions
predictions, confidences = classifier.predict(split.test_paths)
```

#### 4. Feature-Based Traditional ML
```python
from src.detection_engines.ml.feature_based_classifier import (
    FeatureBasedClassifier, MLConfig, FeatureExtractionConfig
)

# Configure feature extraction and ML
feature_config = FeatureExtractionConfig(
    enabled_engines=['ela', 'statistical', 'metadata']
)

ml_config = MLConfig(
    models=['random_forest', 'svm', 'logistic_regression'],
    use_ensemble=True,
    use_hyperparameter_tuning=True
)

# Train classifier
classifier = FeatureBasedClassifier(feature_config, ml_config)
results = classifier.train(train_paths, train_labels, val_paths, val_labels)

# Analyze feature importance
importance = classifier.get_feature_importance()
```

### Training Scripts

#### Feature-Based Classifier Training
```bash
# Basic training (using uv)
uv run python train_feature_classifier.py --max-images 50

# Advanced training with ensemble
uv run python train_feature_classifier.py \
    --max-images 100 \
    --models random_forest gradient_boosting svm \
    --use-ensemble \
    --hyperparameter-tuning \
    --feature-engines ela statistical metadata

# Or without uv
python train_feature_classifier.py --max-images 50
```

#### CNN Training
```bash
# Train ResNet50 model (using uv)
uv run python -c "
from src.detection_engines.ml.cnn_classifier import CNNClassifier, TrainingConfig
from src.detection_engines.ml.dataset_manager import DatasetManager

manager = DatasetManager()
split = manager.create_stratified_split()

config = TrainingConfig(model_name='resnet50', num_epochs=30)
classifier = CNNClassifier(config)
classifier.train(split.train_paths, split.train_labels, split.val_paths, split.val_labels)
classifier.save_model('models/cnn_resnet50.pth')
"

# Or without uv
python -c "..."
```

## 📊 Model Performance

### Traditional Methods
- **ELA**: Fast, effective for JPEG tampering detection
- **Statistical Analysis**: Good for pixel-level manipulations
- **Metadata Analysis**: Excellent for detecting editing software traces

### Machine Learning Methods
- **CNN Classifier**: High accuracy with sufficient training data
- **Feature-Based ML**: Robust performance with interpretable results
- **Ensemble**: Best overall performance combining multiple approaches

## 🧪 Testing

Run the complete test suite:
```bash
# All tests
pytest

# Specific components
pytest tests/test_dataset_manager.py
pytest tests/test_cnn_classifier.py
pytest tests/test_feature_based_classifier.py

# With coverage
pytest --cov=src tests/
```

## 📈 Dataset Requirements

### Structure
```
dataset/
├── fraudes/          # Tampered/fraudulent images
│   ├── image1.jpg
│   ├── image2.png
│   └── ...
└── valids/           # Authentic/valid images
    ├── image1.jpg
    ├── image2.png
    └── ...
```

### Recommendations
- **Minimum**: 50+ images per class for basic training
- **Recommended**: 500+ images per class for robust models
- **Formats**: JPEG, PNG supported
- **Balance**: Maintain roughly equal class distribution

## ⚙️ Configuration

### Environment Variables
```bash
# Optional: Configure logging level
export LOG_LEVEL=INFO

# Optional: Set model cache directory
export MODEL_CACHE_DIR=./models
```

### Configuration Files
- `src/config/settings.py`: Main configuration
- Model-specific configs in training scripts

## 🔍 API Usage

The system includes FastAPI endpoints for web integration:

```python
from fastapi import FastAPI, UploadFile
from src.api import detection_router

app = FastAPI()
app.include_router(detection_router)

# POST /detect - Upload image for analysis
# GET /health - System health check
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

#### Using uv (Recommended)
```bash
# Install with development dependencies
uv sync --extra dev

# Run code formatting
uv run black src/ tests/
uv run isort src/ tests/

# Run linting
uv run flake8 src/ tests/

# Run type checking
uv run mypy src/

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=src tests/
```

#### Using pip (Alternative)
```bash
# Install development dependencies
pip install -e ".[dev]"

# Run code formatting
black src/ tests/
isort src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Traditional forensic techniques based on established computer vision research
- CNN architectures leverage PyTorch's pre-trained models
- Feature extraction inspired by digital forensics literature

## 📚 References

- Error Level Analysis: Krawetz, N. (2007)
- PRNU Analysis: Lukas, J., et al. (2006)
- Copy-Move Detection: Fridrich, A.J., et al. (2003)
- Statistical Analysis: Westfeld, A., & Pfitzmann, A. (1999)

## 🐛 Troubleshooting

### Common Issues

1. **Memory Issues with Large Images**
   ```python
   # Resize images before processing
   from PIL import Image
   img = Image.open('large_image.jpg')
   img = img.resize((1024, 1024))
   ```

2. **CUDA Out of Memory (CNN Training)**
   ```python
   # Reduce batch size
   config = TrainingConfig(batch_size=8)  # Instead of 16 or 32
   ```

3. **Feature Extraction Failures**
   ```python
   # Use basic features only
   feature_config = FeatureExtractionConfig(enabled_engines=[])
   ```

### Performance Tips

- Use GPU for CNN training when available
- Enable multiprocessing for feature extraction
- Cache extracted features for repeated experiments
- Use stratified sampling for balanced training

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation in `docs/`
- Review test cases for usage examples

---

**Built with ❤️ for digital forensics and document security**