# Design Document

## Overview

The ID Tampering Detector is a Python-based system that combines multiple digital forensics techniques to identify manipulated ID documents. The system uses a hybrid approach combining traditional image forensics methods with machine learning to achieve high accuracy in detecting various types of digital tampering including photo substitution, text alterations, and copy-paste manipulations.

## Architecture

The system follows a modular architecture with clear separation of concerns:

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   API Layer     │    │  Processing      │    │   Detection     │
│   (FastAPI)     │───▶│   Pipeline       │───▶│   Engines       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │   File Handler   │    │   ML Models     │
                       └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │   Data Storage   │    │   Training      │
                       └──────────────────┘    │   Pipeline      │
                                               └─────────────────┘
```

## Components and Interfaces

### 1. API Layer
- **FastAPI Application**: RESTful API for image upload and processing
- **Endpoints**:
  - `POST /detect` - Single image tampering detection
  - `POST /detect/batch` - Batch processing of multiple images
  - `GET /health` - System health check
- **Input**: Multipart form data with image files
- **Output**: JSON responses with tampering scores and classifications

### 2. Processing Pipeline
- **ImageProcessor**: Orchestrates the detection workflow
- **PreProcessor**: Handles image validation, format conversion, and normalization
- **FeatureExtractor**: Extracts relevant features for analysis
- **ResultAggregator**: Combines results from multiple detection engines

### 3. Detection Engines

#### Traditional Forensics Engine
- **ErrorLevelAnalyzer**: Implements Error Level Analysis for compression inconsistencies
- **MetadataAnalyzer**: Examines EXIF data and file properties
- **StatisticalAnalyzer**: Performs basic pixel-level statistical analysis and histogram-based anomaly detection
- **PRNUAnalyzer**: Extracts and analyzes Photo Response Non-Uniformity patterns for sensor fingerprinting
- **WaveletAnalyzer**: Performs wavelet-based noise detection and frequency domain analysis
- **CopyMoveDetector**: Identifies duplicated regions using SIFT/ORB features
- **ResamplingDetector**: Uses FFT and Radon transforms to detect rotation/scaling artifacts
- **JPEGGhostDetector**: Analyzes double compression and quantization patterns
- **FaceReplacementDetector**: Specialized detection for face swaps and deepfakes
- **LightingAnalyzer**: Detects shadow and illumination inconsistencies
- **CFAAnalyzer**: Examines Color Filter Array patterns and sensor fingerprints

#### Machine Learning Engine
- **CNNClassifier**: Deep learning model for binary classification (valid/tampered)
- **FeatureBasedClassifier**: Traditional ML using extracted forensic features
- **EnsemblePredictor**: Combines multiple model predictions

### 4. Training Pipeline
- **DatasetManager**: Handles loading and preprocessing of training data
- **ModelTrainer**: Implements training loops for different model types
- **ValidationEngine**: Performs cross-validation and performance evaluation
- **ModelPersistence**: Saves and loads trained models

## Data Models

### Image Processing Models
```python
@dataclass
class ImageData:
    file_path: str
    image_array: np.ndarray
    metadata: Dict[str, Any]
    format: str
    size: Tuple[int, int]

@dataclass
class DetectionResult:
    is_tampered: bool
    confidence_score: float
    tampering_type: Optional[str]
    detection_details: Dict[str, Any]
    processing_time: float
```

### API Models
```python
class DetectionRequest(BaseModel):
    image: UploadFile
    include_details: bool = False
    include_engine_scores: bool = False

class DetectionResponse(BaseModel):
    result: str  # "valid" or "tampered"
    confidence: float  # 0-100
    tampering_type: Optional[str]
    detection_methods: Optional[List[str]]  # Which methods contributed to result
    engine_scores: Optional[Dict[str, float]]  # Individual engine confidence scores
    details: Optional[Dict[str, Any]]
    processing_time: float
```

### Training Models
```python
@dataclass
class TrainingConfig:
    model_type: str
    batch_size: int
    epochs: int
    learning_rate: float
    validation_split: float
    selected_features: Optional[List[str]]  # Configurable feature selection from detection engines

@dataclass
class ModelMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: np.ndarray
```

## Error Handling

### Input Validation
- File format validation (JPEG, PNG, JPG only)
- File size limits (max 10MB per image)
- Image corruption detection
- Metadata extraction error handling

### Processing Errors
- Memory management for large images
- Timeout handling for long-running processes
- Model loading failures
- Feature extraction errors

### API Error Responses
```python
class ErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[Dict[str, Any]]
    timestamp: datetime
```

## Testing Strategy

### Unit Testing
- Individual detection engine testing with known tampered/valid samples
- API endpoint testing with various input scenarios
- Model performance testing with validation datasets
- Error handling verification

### Integration Testing
- End-to-end pipeline testing with real ID document images
- Batch processing performance testing
- API load testing with concurrent requests
- Cross-validation with external forensics tools

### Performance Testing
- Processing time benchmarks for different image sizes
- Memory usage profiling during batch processing
- Model inference speed optimization
- API response time monitoring

### Dataset Testing
- Training/validation split verification
- Data augmentation pipeline testing
- Model generalization testing with unseen data
- Bias detection across different ID document types

## Implementation Details

### Technology Stack
- **Framework**: FastAPI for REST API
- **Image Processing**: OpenCV, PIL for image manipulation
- **Machine Learning**: PyTorch/TensorFlow for deep learning models, scikit-learn for traditional ML
- **Digital Forensics**: Custom implementations of ELA, statistical analysis
- **Feature Detection**: OpenCV SIFT/ORB for copy-move detection
- **Data Handling**: NumPy, Pandas for data processing
- **Logging**: Python logging with structured output

### Model Training Approach
1. **Data Preparation**: Augment existing fraud/valid datasets with synthetic tampering
2. **Feature Engineering**: Extract forensic features (ELA, statistical measures, metadata)
3. **Model Architecture**: CNN for end-to-end learning + ensemble with traditional features
4. **Training Strategy**: Transfer learning from pre-trained vision models, fine-tuned on ID documents
5. **Validation**: K-fold cross-validation with stratified sampling

### Deployment Considerations
- Containerized deployment with Docker
- Model versioning and A/B testing capabilities
- Horizontal scaling for batch processing
- Monitoring and alerting for model performance degradation