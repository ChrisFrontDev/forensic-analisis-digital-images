"""
Feature-based traditional ML classifier for ID tampering detection.

This module implements traditional machine learning classifiers using features
extracted from forensic detection engines, with ensemble methods and
hyperparameter tuning capabilities.

DTYPE STRATEGY:
===============
This module uses np.float32 for all feature values to optimize ML performance:

Memory Efficiency:
- np.float32: 4 bytes per value
- np.float64: 8 bytes per value  
- 50% memory savings for large datasets

ML Framework Compatibility:
- PyTorch default: torch.float32
- TensorFlow default: tf.float32
- Scikit-learn: optimized for float32

Precision Trade-offs:
- float32: ~7 decimal digits (sufficient for image features)
- float64: ~15 decimal digits (unnecessary for most ML features)

Performance Benefits:
- Faster vectorized operations
- Better CPU cache utilization
- Reduced memory bandwidth requirements

Use to_python_types() method only when serialization is required (JSON, APIs).
"""

import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
import numbers

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier,
    VotingClassifier,
    BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import (
    GridSearchCV, 
    cross_val_score, 
    StratifiedKFold,
    validation_curve
)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
from sklearn.pipeline import Pipeline
import cv2
from PIL import Image

# Import traditional detection engines
from ..traditional.ela_detector import ErrorLevelAnalyzer
from ..traditional.statistical_detector import StatisticalAnalyzer
from ..traditional.metadata_detector import MetadataAnalyzer
from ..traditional.copy_move_detector import CopyMoveDetector
from ..traditional.prnu_detector import PRNUAnalyzer
from ..traditional.wavelet_analyzer import WaveletAnalyzer
from ..traditional.resampling_detector import ResamplingDetector
from ..traditional.jpeg_ghost_detector import JPEGGhostDetector
from ..traditional.lighting_detector import LightingAnalyzer
from ..traditional.cfa_analyzer import CFAAnalyzer

# Import image loading utilities
from ...utils.image_loader import ImageLoader


@dataclass
class FeatureExtractionConfig:
    """Configuration for feature extraction."""
    enabled_engines: List[str] = None  # None means all engines
    extract_ela_features: bool = True
    extract_statistical_features: bool = True
    extract_metadata_features: bool = True
    extract_copy_move_features: bool = True
    extract_prnu_features: bool = True
    extract_wavelet_features: bool = True
    extract_resampling_features: bool = True
    extract_jpeg_ghost_features: bool = True
    extract_lighting_features: bool = True
    extract_cfa_features: bool = True
    
    def __post_init__(self):
        if self.enabled_engines is None:
            self.enabled_engines = [
                'ela', 'statistical', 'metadata', 'copy_move', 'prnu',
                'wavelet', 'resampling', 'jpeg_ghost', 'lighting', 'cfa'
            ]


@dataclass
class MLConfig:
    """Configuration for traditional ML training."""
    models: List[str] = None  # None means all models
    use_ensemble: bool = True
    use_feature_selection: bool = True
    use_hyperparameter_tuning: bool = True
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    n_jobs: int = -1  # Use all available cores
    
    def __post_init__(self):
        if self.models is None:
            self.models = [
                'random_forest', 'gradient_boosting', 'svm', 
                'logistic_regression', 'knn', 'naive_bayes'
            ]


class FeatureExtractor:
    """
    Extracts features from images using traditional forensic engines.
    
    This class uses np.float32 for all feature values for optimal ML performance:
    - Memory efficiency: 50% less memory than float64 (4 bytes vs 8 bytes)
    - ML compatibility: Default dtype for PyTorch, TensorFlow, and scikit-learn
    - Sufficient precision: ~7 decimal digits adequate for image feature values
    - Performance: Faster computation and better cache utilization
    """
    
    def __init__(self, config: FeatureExtractionConfig):
        """
        Initialize feature extractor.
        
        Args:
            config: Feature extraction configuration
        """
        self.config = config
        self.image_loader = ImageLoader()
        self._initialize_engines()
    
    def _initialize_engines(self) -> None:
        """Initialize forensic detection engines."""
        self.engines = {}
        
        if 'ela' in self.config.enabled_engines and self.config.extract_ela_features:
            self.engines['ela'] = ErrorLevelAnalyzer()
        
        if 'statistical' in self.config.enabled_engines and self.config.extract_statistical_features:
            self.engines['statistical'] = StatisticalAnalyzer()
        
        if 'metadata' in self.config.enabled_engines and self.config.extract_metadata_features:
            self.engines['metadata'] = MetadataAnalyzer()
        
        if 'copy_move' in self.config.enabled_engines and self.config.extract_copy_move_features:
            self.engines['copy_move'] = CopyMoveDetector()
        
        if 'prnu' in self.config.enabled_engines and self.config.extract_prnu_features:
            self.engines['prnu'] = PRNUAnalyzer()
        
        if 'wavelet' in self.config.enabled_engines and self.config.extract_wavelet_features:
            self.engines['wavelet'] = WaveletAnalyzer()
        
        if 'resampling' in self.config.enabled_engines and self.config.extract_resampling_features:
            self.engines['resampling'] = ResamplingDetector()
        
        if 'jpeg_ghost' in self.config.enabled_engines and self.config.extract_jpeg_ghost_features:
            self.engines['jpeg_ghost'] = JPEGGhostDetector()
        
        if 'lighting' in self.config.enabled_engines and self.config.extract_lighting_features:
            self.engines['lighting'] = LightingAnalyzer()
        
        if 'cfa' in self.config.enabled_engines and self.config.extract_cfa_features:
            self.engines['cfa'] = CFAAnalyzer()
    
    def _extract_basic_image_features(self, image_path: str) -> Dict[str, np.number]:
        """
        Extract basic image features using np.float32 for ML optimization.
        
        Returns features as np.float32 because:
        - Image statistics (mean, std, etc.) don't need float64 precision
        - 50% memory savings: critical for large datasets
        - Compatible with all ML frameworks (PyTorch, TensorFlow, scikit-learn)
        - Faster vectorized operations
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {}
            
            # Basic properties
            height, width, channels = image.shape
            
            # Color statistics
            mean_rgb = np.mean(image, axis=(0, 1))
            std_rgb = np.std(image, axis=(0, 1))
            
            # Histogram features
            hist_features = []
            for i in range(channels):
                hist = cv2.calcHist([image], [i], None, [256], [0, 256])
                hist_features.extend([
                    np.mean(hist),
                    np.std(hist),
                    np.max(hist),
                    np.min(hist)
                ])
            
            # Edge density
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (height * width)
            
            # Texture features (Local Binary Pattern approximation)
            texture_variance = np.var(gray)
            
            # Convert all features to np.float32 for ML optimization
            # This provides the best balance of precision, memory usage, and performance
            features = {
                'width': np.float32(width),
                'height': np.float32(height),
                'aspect_ratio': np.float32(width / height),
                'total_pixels': np.float32(width * height),
                'mean_r': np.float32(mean_rgb[2]),
                'mean_g': np.float32(mean_rgb[1]),
                'mean_b': np.float32(mean_rgb[0]),
                'std_r': np.float32(std_rgb[2]),
                'std_g': np.float32(std_rgb[1]),
                'std_b': np.float32(std_rgb[0]),
                'edge_density': np.float32(edge_density),
                'texture_variance': np.float32(texture_variance),
            }
            
            # Add histogram features as np.float32
            # Histogram statistics don't require high precision but benefit from memory efficiency
            for i, val in enumerate(hist_features):
                features[f'hist_feature_{i}'] = np.float32(val)
            
            return features
            
        except Exception as e:
            print(f"Warning: Could not extract basic features from {image_path}: {e}")
            return {}
    
    def _safe_engine_call(self, engine_name: str, image_path: str) -> Dict[str, np.number]:
        """
        Safely call a detection engine and extract numerical features as np.float32.
        
        Converts all forensic engine outputs to np.float32 for consistency and ML optimization.
        This ensures uniform dtype across all features regardless of source engine.
        """
        try:
            engine = self.engines.get(engine_name)
            if engine is None:
                return {}
            
            # Load image data
            try:
                image_data = self.image_loader.load_from_file(image_path, validate=False)
            except Exception as e:
                print(f"{engine_name.title()} analysis failed: Failed to load image: {str(e)}")
                return {}
            
            # Call the engine's analyze method with appropriate data type
            if hasattr(engine, 'analyze'):
                if engine_name == 'metadata':
                    # Metadata analyzer expects ImageMetadata
                    result = engine.analyze(image_data.metadata)
                elif engine_name in ['ela', 'jpeg_ghost']:
                    # ELA and JPEG ghost detectors need image format information
                    image_format = 'JPEG' if image_data.metadata.format.name == 'JPEG' else 'PNG'
                    result = engine.analyze(image_data.image_array, image_format)
                else:
                    # All other engines expect only numpy arrays
                    result = engine.analyze(image_data.image_array)
                
                # Extract numerical features from the result
                features = {}
                
                # Extract core forensic metrics as np.float32
                # Confidence scores and probabilities are naturally in [0,1] range
                # where float32 precision (7 decimal places) is more than sufficient
                if hasattr(result, 'confidence'):
                    features[f'{engine_name}_confidence'] = np.float32(result.confidence)
                
                if hasattr(result, 'tampering_probability'):
                    features[f'{engine_name}_tampering_prob'] = np.float32(result.tampering_probability)
                
                if hasattr(result, 'processing_time'):
                    features[f'{engine_name}_processing_time'] = np.float32(result.processing_time)
                
                # Extract additional numerical info
                if hasattr(result, 'additional_info') and result.additional_info:
                    for key, value in result.additional_info.items():
                        # Convert all numeric values to np.float32 for consistency
                        # This ensures uniform dtype regardless of original engine output type
                        if isinstance(value, (int, float, np.number)):
                            features[f'{engine_name}_{key}'] = np.float32(value)
                        elif isinstance(value, bool):
                            # Convert boolean to float32 (0.0 or 1.0) for ML compatibility
                            features[f'{engine_name}_{key}'] = np.float32(value)
                        elif isinstance(value, str):
                            # Try to convert string to numeric if possible
                            try:
                                features[f'{engine_name}_{key}'] = np.float32(value)
                            except (ValueError, TypeError):
                                # Skip non-numeric strings - they can't be used as ML features
                                pass
                        elif isinstance(value, (list, tuple)) and len(value) > 0:
                            if all(isinstance(x, (int, float, np.number)) for x in value):
                                # Extract first 5 values from arrays/lists as separate features
                                for i, v in enumerate(value[:5]):  # Limit to first 5 values
                                    features[f'{engine_name}_{key}_{i}'] = np.float32(v)
                
                return features
            
            return {}
            
        except Exception as e:
            print(f"{engine_name.title()} analysis failed: {str(e)}")
            return {}
    
    def extract_features(self, image_path: str) -> Dict[str, np.number]:
        """
        Extract all features from an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary of feature names and numpy values
        """
        features = {}
        
        # Extract basic image features
        basic_features = self._extract_basic_image_features(image_path)
        features.update(basic_features)
        
        # Extract features from each enabled engine
        for engine_name in self.engines.keys():
            engine_features = self._safe_engine_call(engine_name, image_path)
            features.update(engine_features)
        
        return features
    
    def to_python_types(self, features: Dict[str, np.number]) -> Dict[str, float]:
        """
        Convert numpy features to Python types for serialization.
        
        Use this method when you need to:
        - Serialize features to JSON (JSON doesn't support numpy types)
        - Send features via REST APIs (which expect Python types)
        - Store features in databases that don't support numpy types
        
        Note: This converts np.float32 to Python float (float64), increasing memory usage.
        Only use when serialization is required, not for ML training/inference.
        
        Args:
            features: Dictionary with numpy feature values
            
        Returns:
            Dictionary with Python float values (float64)
        """
        return {k: float(v) for k, v in features.items()}
    
    def extract_features_batch(self, image_paths: List[str]) -> pd.DataFrame:
        """
        Extract features from multiple images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            DataFrame with features for each image
        """
        all_features = []
        
        for i, image_path in enumerate(image_paths):
            print(f"Extracting features from image {i+1}/{len(image_paths)}: {Path(image_path).name}")
            features = self.extract_features(image_path)
            features['image_path'] = image_path
            all_features.append(features)
        
        # Convert to DataFrame and handle missing values
        df = pd.DataFrame(all_features)
        
        # Fill NaN values with 0 (or median for numerical columns)
        for col in df.columns:
            if col != 'image_path':
                if df[col].dtype in ['float64', 'int64']:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(0)
        
        return df


class FeatureBasedClassifier:
    """
    Traditional ML classifier using features from forensic engines.
    """
    
    def __init__(
        self, 
        feature_config: FeatureExtractionConfig = None,
        ml_config: MLConfig = None
    ):
        """
        Initialize feature-based classifier.
        
        Args:
            feature_config: Feature extraction configuration
            ml_config: ML training configuration
        """
        self.feature_config = feature_config or FeatureExtractionConfig()
        self.ml_config = ml_config or MLConfig()
        
        self.feature_extractor = FeatureExtractor(self.feature_config)
        self.models = {}
        self.ensemble_model = None
        self.scaler = None
        self.feature_selector = None
        self.feature_names = []
        self.training_history = {}
    
    def _create_models(self) -> Dict[str, Any]:
        """Create individual ML models."""
        models = {}
        
        if 'random_forest' in self.ml_config.models:
            models['random_forest'] = RandomForestClassifier(
                n_estimators=100,
                random_state=self.ml_config.random_state,
                n_jobs=self.ml_config.n_jobs
            )
        
        if 'gradient_boosting' in self.ml_config.models:
            models['gradient_boosting'] = GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.ml_config.random_state
            )
        
        if 'svm' in self.ml_config.models:
            models['svm'] = SVC(
                probability=True,
                random_state=self.ml_config.random_state
            )
        
        if 'logistic_regression' in self.ml_config.models:
            models['logistic_regression'] = LogisticRegression(
                random_state=self.ml_config.random_state,
                n_jobs=self.ml_config.n_jobs,
                max_iter=1000
            )
        
        if 'knn' in self.ml_config.models:
            models['knn'] = KNeighborsClassifier(
                n_neighbors=5,
                n_jobs=self.ml_config.n_jobs
            )
        
        if 'naive_bayes' in self.ml_config.models:
            models['naive_bayes'] = GaussianNB()
        
        return models
    
    def _get_hyperparameter_grids(self) -> Dict[str, Dict]:
        """Get hyperparameter grids for tuning."""
        return {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'svm': {
                'C': [0.1, 1, 10],
                'gamma': ['scale', 'auto', 0.001, 0.01],
                'kernel': ['rbf', 'linear']
            },
            'logistic_regression': {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'knn': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
        }
    
    def train(
        self,
        train_paths: List[str],
        train_labels: List[int],
        val_paths: List[str],
        val_labels: List[int]
    ) -> Dict[str, Any]:
        """
        Train the feature-based classifier.
        
        Args:
            train_paths: Training image paths
            train_labels: Training labels
            val_paths: Validation image paths
            val_labels: Validation labels
            
        Returns:
            Training results and metrics
        """
        print("Starting feature-based classifier training...")
        start_time = time.time()
        
        # Extract features
        print("Extracting features from training images...")
        train_features_df = self.feature_extractor.extract_features_batch(train_paths)
        
        print("Extracting features from validation images...")
        val_features_df = self.feature_extractor.extract_features_batch(val_paths)
        
        # Prepare feature matrices
        feature_columns = [col for col in train_features_df.columns if col != 'image_path']
        self.feature_names = feature_columns
        
        X_train = train_features_df[feature_columns].values
        y_train = np.array(train_labels)
        X_val = val_features_df[feature_columns].values
        y_val = np.array(val_labels)
        
        print(f"Training with {X_train.shape[1]} features")
        
        # Feature selection first (before scaling)
        if self.ml_config.use_feature_selection:
            print("Performing feature selection...")
            self.feature_selector = SelectKBest(
                score_func=f_classif, 
                k=min(50, X_train.shape[1])  # Select top 50 features or all if less
            )
            X_train = self.feature_selector.fit_transform(X_train, y_train)
            X_val = self.feature_selector.transform(X_val)
            
            # Update feature names
            selected_indices = self.feature_selector.get_support(indices=True)
            self.feature_names = [self.feature_names[i] for i in selected_indices]
            print(f"Selected {len(self.feature_names)} features")
        
        # Scale features after selection
        self.scaler = RobustScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Create and train models
        self.models = self._create_models()
        results = {}
        
        for model_name, model in self.models.items():
            print(f"Training {model_name}...")
            
            if self.ml_config.use_hyperparameter_tuning and model_name in self._get_hyperparameter_grids():
                # Hyperparameter tuning
                param_grid = self._get_hyperparameter_grids()[model_name]
                grid_search = GridSearchCV(
                    model,
                    param_grid,
                    cv=self.ml_config.cv_folds,
                    scoring='f1',
                    n_jobs=self.ml_config.n_jobs
                )
                grid_search.fit(X_train_scaled, y_train)
                best_model = grid_search.best_estimator_
                self.models[model_name] = best_model
                
                print(f"Best parameters for {model_name}: {grid_search.best_params_}")
            else:
                # Train without hyperparameter tuning
                model.fit(X_train_scaled, y_train)
            
            # Evaluate on validation set
            val_predictions = self.models[model_name].predict(X_val_scaled)
            val_proba = self.models[model_name].predict_proba(X_val_scaled)
            # Handle case where only one class is present
            if val_proba.shape[1] == 1:
                val_probabilities = val_proba[:, 0]
            else:
                val_probabilities = val_proba[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_val, val_predictions)
            precision = precision_score(y_val, val_predictions, average='weighted', zero_division=0)
            recall = recall_score(y_val, val_predictions, average='weighted', zero_division=0)
            f1 = f1_score(y_val, val_predictions, average='weighted', zero_division=0)
            auc = roc_auc_score(y_val, val_probabilities)
            
            results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc
            }
            
            print(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")
        
        # Create ensemble model
        if self.ml_config.use_ensemble and len(self.models) > 1:
            print("Creating ensemble model...")
            estimators = [(name, model) for name, model in self.models.items()]
            self.ensemble_model = VotingClassifier(
                estimators=estimators,
                voting='soft'
            )
            self.ensemble_model.fit(X_train_scaled, y_train)
            
            # Evaluate ensemble
            ensemble_predictions = self.ensemble_model.predict(X_val_scaled)
            ensemble_proba = self.ensemble_model.predict_proba(X_val_scaled)
            # Handle case where only one class is present
            if ensemble_proba.shape[1] == 1:
                ensemble_probabilities = ensemble_proba[:, 0]
            else:
                ensemble_probabilities = ensemble_proba[:, 1]
            
            ensemble_accuracy = accuracy_score(y_val, ensemble_predictions)
            ensemble_precision = precision_score(y_val, ensemble_predictions, average='weighted', zero_division=0)
            ensemble_recall = recall_score(y_val, ensemble_predictions, average='weighted', zero_division=0)
            ensemble_f1 = f1_score(y_val, ensemble_predictions, average='weighted', zero_division=0)
            ensemble_auc = roc_auc_score(y_val, ensemble_probabilities)
            
            results['ensemble'] = {
                'accuracy': ensemble_accuracy,
                'precision': ensemble_precision,
                'recall': ensemble_recall,
                'f1_score': ensemble_f1,
                'auc': ensemble_auc
            }
            
            print(f"Ensemble - Accuracy: {ensemble_accuracy:.4f}, F1: {ensemble_f1:.4f}, AUC: {ensemble_auc:.4f}")
        
        # Store training history
        self.training_history = {
            'results': results,
            'feature_count': len(self.feature_names),
            'training_time': time.time() - start_time,
            'feature_names': self.feature_names
        }
        
        print(f"Training completed in {self.training_history['training_time']:.2f} seconds")
        return self.training_history
    
    def predict(self, image_paths: List[str], use_ensemble: bool = True) -> Tuple[List[int], List[float]]:
        """
        Make predictions on images.
        
        Args:
            image_paths: List of image paths to predict
            use_ensemble: Whether to use ensemble model if available
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if not self.models and not self.ensemble_model:
            raise ValueError("No trained models available")
        
        # Extract features
        features_df = self.feature_extractor.extract_features_batch(image_paths)
        
        # Get all original feature columns (before selection)
        all_feature_columns = [col for col in features_df.columns if col != 'image_path']
        X = features_df[all_feature_columns].values
        
        # Apply feature selection first (if used during training)
        if self.feature_selector is not None:
            X = self.feature_selector.transform(X)
        
        # Scale features after selection
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        if use_ensemble and self.ensemble_model is not None:
            predictions = self.ensemble_model.predict(X_scaled)
            proba = self.ensemble_model.predict_proba(X_scaled)
            # Handle case where only one class is present
            if proba.shape[1] == 1:
                probabilities = proba[:, 0]
            else:
                probabilities = proba[:, 1]
        else:
            # Use the best performing individual model
            best_model_name = max(
                self.training_history['results'].keys(),
                key=lambda x: self.training_history['results'][x]['f1_score']
            )
            best_model = self.models[best_model_name]
            predictions = best_model.predict(X_scaled)
            proba = best_model.predict_proba(X_scaled)
            # Handle case where only one class is present
            if proba.shape[1] == 1:
                probabilities = proba[:, 0]
            else:
                probabilities = proba[:, 1]
        
        return predictions.tolist(), probabilities.tolist()
    
    def evaluate(
        self,
        test_paths: List[str],
        test_labels: List[int],
        use_ensemble: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            test_paths: Test image paths
            test_labels: Test labels
            use_ensemble: Whether to use ensemble model if available
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions, probabilities = self.predict(test_paths, use_ensemble)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        precision = precision_score(test_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(test_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(test_labels, predictions, average='weighted', zero_division=0)
        auc = roc_auc_score(test_labels, probabilities)
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, predictions)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(test_labels, predictions),
            'avg_confidence': np.mean(probabilities)
        }
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        model_data = {
            'models': self.models,
            'ensemble_model': self.ensemble_model,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'feature_names': self.feature_names,
            'feature_config': self.feature_config,
            'ml_config': self.ml_config,
            'training_history': self.training_history
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.models = model_data['models']
        self.ensemble_model = model_data['ensemble_model']
        self.scaler = model_data['scaler']
        self.feature_selector = model_data['feature_selector']
        self.feature_names = model_data['feature_names']
        self.feature_config = model_data['feature_config']
        self.ml_config = model_data['ml_config']
        self.training_history = model_data['training_history']
        
        # Recreate feature extractor
        self.feature_extractor = FeatureExtractor(self.feature_config)
    
    def get_feature_importance(self, model_name: str = None) -> Dict[str, float]:
        """
        Get feature importance from trained models.
        
        Args:
            model_name: Specific model name, or None for ensemble
            
        Returns:
            Dictionary of feature names and their importance scores
        """
        if model_name and model_name in self.models:
            model = self.models[model_name]
        elif self.ensemble_model is not None:
            # For ensemble, average the feature importance from tree-based models
            importances = []
            for name, estimator in self.ensemble_model.named_estimators_.items():
                if hasattr(estimator, 'feature_importances_'):
                    importances.append(estimator.feature_importances_)
            
            if importances:
                avg_importance = np.mean(importances, axis=0)
                return dict(zip(self.feature_names, avg_importance))
            else:
                return {}
        else:
            return {}
        
        if hasattr(model, 'feature_importances_'):
            return dict(zip(self.feature_names, model.feature_importances_))
        elif hasattr(model, 'coef_'):
            # For linear models, use absolute coefficients
            return dict(zip(self.feature_names, np.abs(model.coef_[0])))
        else:
            return {}