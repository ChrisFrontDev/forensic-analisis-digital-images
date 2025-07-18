"""
Ensemble prediction system for ID tampering detection.

This module implements an ensemble predictor that combines CNN and traditional ML results
using weighted voting and confidence score aggregation logic, with model performance
comparison and selection algorithms.
"""

import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from .cnn_classifier import CNNClassifier, TrainingConfig as CNNConfig
from .feature_based_classifier import FeatureBasedClassifier, FeatureExtractionConfig, MLConfig
from ...models.image import DetectionResult, DetectionScore, DetectionMethod, TamperingType


class EnsembleMethod(str, Enum):
    """Ensemble combination methods."""
    WEIGHTED_VOTING = "weighted_voting"
    AVERAGE_VOTING = "average_voting"
    MAX_VOTING = "max_voting"
    STACKING = "stacking"
    DYNAMIC_WEIGHTING = "dynamic_weighting"


@dataclass
class EnsembleConfig:
    """Configuration for ensemble prediction."""
    method: EnsembleMethod = EnsembleMethod.WEIGHTED_VOTING
    cnn_weight: float = 0.6
    traditional_ml_weight: float = 0.4
    confidence_threshold: float = 0.5
    use_confidence_weighting: bool = True
    min_confidence_for_prediction: float = 0.3
    enable_model_selection: bool = True
    performance_window: int = 100  # Number of recent predictions to consider for dynamic weighting
    
    def __post_init__(self):
        # Normalize weights
        total_weight = self.cnn_weight + self.traditional_ml_weight
        if total_weight > 0:
            self.cnn_weight /= total_weight
            self.traditional_ml_weight /= total_weight
        else:
            self.cnn_weight = 0.5
            self.traditional_ml_weight = 0.5


@dataclass
class ModelPerformance:
    """Model performance metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc: float
    avg_confidence: float
    prediction_count: int
    last_updated: float  # timestamp


@dataclass
class EnsemblePrediction:
    """Ensemble prediction result."""
    prediction: int  # 0=valid, 1=tampered
    confidence: float
    tampering_probability: float
    individual_predictions: Dict[str, Dict[str, float]]
    ensemble_method: str
    processing_time: float
    model_weights: Dict[str, float]


class EnsemblePredictor:
    """
    Ensemble predictor combining CNN and traditional ML results.
    """
    
    def __init__(
        self,
        config: EnsembleConfig = None,
        cnn_model_path: Optional[str] = None,
        traditional_ml_model_path: Optional[str] = None
    ):
        """
        Initialize ensemble predictor.
        
        Args:
            config: Ensemble configuration
            cnn_model_path: Path to trained CNN model
            traditional_ml_model_path: Path to trained traditional ML model
        """
        self.config = config or EnsembleConfig()
        
        # Initialize models
        self.cnn_classifier = None
        self.traditional_ml_classifier = None
        
        # Performance tracking
        self.model_performance = {
            'cnn': ModelPerformance(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, time.time()),
            'traditional_ml': ModelPerformance(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, time.time()),
            'ensemble': ModelPerformance(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, time.time())
        }
        
        # Recent predictions for dynamic weighting
        self.recent_predictions = []
        
        # Load models if paths provided
        if cnn_model_path and os.path.exists(cnn_model_path):
            self.load_cnn_model(cnn_model_path)
        
        if traditional_ml_model_path and os.path.exists(traditional_ml_model_path):
            self.load_traditional_ml_model(traditional_ml_model_path)
    
    def load_cnn_model(self, model_path: str) -> None:
        """Load CNN model."""
        try:
            self.cnn_classifier = CNNClassifier(CNNConfig())
            self.cnn_classifier.load_model(model_path)
            print(f"CNN model loaded from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load CNN model from {model_path}: {e}")
            self.cnn_classifier = None
    
    def load_traditional_ml_model(self, model_path: str) -> None:
        """Load traditional ML model."""
        try:
            self.traditional_ml_classifier = FeatureBasedClassifier()
            self.traditional_ml_classifier.load_model(model_path)
            print(f"Traditional ML model loaded from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load traditional ML model from {model_path}: {e}")
            self.traditional_ml_classifier = None
    
    def _get_cnn_predictions(self, image_paths: List[str]) -> Tuple[List[int], List[float]]:
        """Get predictions from CNN model."""
        if self.cnn_classifier is None:
            return [0] * len(image_paths), [0.5] * len(image_paths)
        
        try:
            return self.cnn_classifier.predict(image_paths)
        except Exception as e:
            print(f"Warning: CNN prediction failed: {e}")
            return [0] * len(image_paths), [0.5] * len(image_paths)
    
    def _get_traditional_ml_predictions(self, image_paths: List[str]) -> Tuple[List[int], List[float]]:
        """Get predictions from traditional ML model."""
        if self.traditional_ml_classifier is None:
            return [0] * len(image_paths), [0.5] * len(image_paths)
        
        try:
            return self.traditional_ml_classifier.predict(image_paths, use_ensemble=True)
        except Exception as e:
            print(f"Warning: Traditional ML prediction failed: {e}")
            return [0] * len(image_paths), [0.5] * len(image_paths)
    
    def _weighted_voting(
        self,
        cnn_predictions: List[int],
        cnn_confidences: List[float],
        ml_predictions: List[int],
        ml_confidences: List[float]
    ) -> Tuple[List[int], List[float], List[float]]:
        """Combine predictions using weighted voting."""
        ensemble_predictions = []
        ensemble_confidences = []
        ensemble_probabilities = []
        
        # Get current weights
        cnn_weight = self.config.cnn_weight
        ml_weight = self.config.traditional_ml_weight
        
        # Dynamic weighting based on recent performance
        if self.config.method == EnsembleMethod.DYNAMIC_WEIGHTING and len(self.recent_predictions) > 10:
            cnn_weight, ml_weight = self._calculate_dynamic_weights()
        
        for i in range(len(cnn_predictions)):
            cnn_pred = cnn_predictions[i]
            cnn_conf = cnn_confidences[i]
            ml_pred = ml_predictions[i]
            ml_conf = ml_confidences[i]
            
            if self.config.use_confidence_weighting:
                # Weight by confidence scores
                total_conf = cnn_conf + ml_conf
                if total_conf > 0:
                    cnn_w = (cnn_conf / total_conf) * cnn_weight
                    ml_w = (ml_conf / total_conf) * ml_weight
                else:
                    cnn_w = cnn_weight
                    ml_w = ml_weight
            else:
                cnn_w = cnn_weight
                ml_w = ml_weight
            
            # Calculate weighted probability
            cnn_prob = cnn_conf if cnn_pred == 1 else (1 - cnn_conf)
            ml_prob = ml_conf if ml_pred == 1 else (1 - ml_conf)
            
            weighted_prob = (cnn_w * cnn_prob) + (ml_w * ml_prob)
            
            # Make final prediction
            final_pred = 1 if weighted_prob > self.config.confidence_threshold else 0
            final_conf = weighted_prob if final_pred == 1 else (1 - weighted_prob)
            
            # Ensure minimum confidence
            if final_conf < self.config.min_confidence_for_prediction:
                final_conf = self.config.min_confidence_for_prediction
            
            ensemble_predictions.append(final_pred)
            ensemble_confidences.append(final_conf)
            ensemble_probabilities.append(weighted_prob)
        
        return ensemble_predictions, ensemble_confidences, ensemble_probabilities
    
    def _average_voting(
        self,
        cnn_predictions: List[int],
        cnn_confidences: List[float],
        ml_predictions: List[int],
        ml_confidences: List[float]
    ) -> Tuple[List[int], List[float], List[float]]:
        """Combine predictions using simple averaging."""
        ensemble_predictions = []
        ensemble_confidences = []
        ensemble_probabilities = []
        
        for i in range(len(cnn_predictions)):
            cnn_pred = cnn_predictions[i]
            cnn_conf = cnn_confidences[i]
            ml_pred = ml_predictions[i]
            ml_conf = ml_confidences[i]
            
            # Convert to probabilities
            cnn_prob = cnn_conf if cnn_pred == 1 else (1 - cnn_conf)
            ml_prob = ml_conf if ml_pred == 1 else (1 - ml_conf)
            
            # Average probabilities
            avg_prob = (cnn_prob + ml_prob) / 2
            
            # Make final prediction
            final_pred = 1 if avg_prob > self.config.confidence_threshold else 0
            final_conf = avg_prob if final_pred == 1 else (1 - avg_prob)
            
            ensemble_predictions.append(final_pred)
            ensemble_confidences.append(final_conf)
            ensemble_probabilities.append(avg_prob)
        
        return ensemble_predictions, ensemble_confidences, ensemble_probabilities
    
    def _max_voting(
        self,
        cnn_predictions: List[int],
        cnn_confidences: List[float],
        ml_predictions: List[int],
        ml_confidences: List[float]
    ) -> Tuple[List[int], List[float], List[float]]:
        """Combine predictions using maximum confidence."""
        ensemble_predictions = []
        ensemble_confidences = []
        ensemble_probabilities = []
        
        for i in range(len(cnn_predictions)):
            cnn_pred = cnn_predictions[i]
            cnn_conf = cnn_confidences[i]
            ml_pred = ml_predictions[i]
            ml_conf = ml_confidences[i]
            
            # Choose prediction with higher confidence
            if cnn_conf >= ml_conf:
                final_pred = cnn_pred
                final_conf = cnn_conf
                prob = cnn_conf if cnn_pred == 1 else (1 - cnn_conf)
            else:
                final_pred = ml_pred
                final_conf = ml_conf
                prob = ml_conf if ml_pred == 1 else (1 - ml_conf)
            
            ensemble_predictions.append(final_pred)
            ensemble_confidences.append(final_conf)
            ensemble_probabilities.append(prob)
        
        return ensemble_predictions, ensemble_confidences, ensemble_probabilities
    
    def _calculate_dynamic_weights(self) -> Tuple[float, float]:
        """Calculate dynamic weights based on recent performance."""
        if len(self.recent_predictions) < 10:
            return self.config.cnn_weight, self.config.traditional_ml_weight
        
        # Get recent predictions within the performance window
        recent = self.recent_predictions[-self.config.performance_window:]
        
        cnn_correct = 0
        ml_correct = 0
        total = 0
        
        for pred_data in recent:
            if 'ground_truth' in pred_data:
                total += 1
                if pred_data['cnn_prediction'] == pred_data['ground_truth']:
                    cnn_correct += 1
                if pred_data['ml_prediction'] == pred_data['ground_truth']:
                    ml_correct += 1
        
        if total == 0:
            return self.config.cnn_weight, self.config.traditional_ml_weight
        
        # Calculate accuracy-based weights
        cnn_accuracy = cnn_correct / total
        ml_accuracy = ml_correct / total
        
        total_accuracy = cnn_accuracy + ml_accuracy
        if total_accuracy > 0:
            cnn_weight = cnn_accuracy / total_accuracy
            ml_weight = ml_accuracy / total_accuracy
        else:
            cnn_weight = 0.5
            ml_weight = 0.5
        
        # Smooth with original weights to avoid extreme changes
        alpha = 0.7  # Weight for new performance, 0.3 for original weights
        final_cnn_weight = alpha * cnn_weight + (1 - alpha) * self.config.cnn_weight
        final_ml_weight = alpha * ml_weight + (1 - alpha) * self.config.traditional_ml_weight
        
        # Normalize
        total_weight = final_cnn_weight + final_ml_weight
        if total_weight > 0:
            final_cnn_weight /= total_weight
            final_ml_weight /= total_weight
        
        return final_cnn_weight, final_ml_weight
    
    def predict(self, image_paths: List[str]) -> List[EnsemblePrediction]:
        """
        Make ensemble predictions on images.
        
        Args:
            image_paths: List of image paths to predict
            
        Returns:
            List of ensemble prediction results
        """
        start_time = time.time()
        
        # Get predictions from individual models
        cnn_predictions, cnn_confidences = self._get_cnn_predictions(image_paths)
        ml_predictions, ml_confidences = self._get_traditional_ml_predictions(image_paths)
        
        # Combine predictions based on ensemble method
        if self.config.method == EnsembleMethod.WEIGHTED_VOTING or self.config.method == EnsembleMethod.DYNAMIC_WEIGHTING:
            ensemble_preds, ensemble_confs, ensemble_probs = self._weighted_voting(
                cnn_predictions, cnn_confidences, ml_predictions, ml_confidences
            )
        elif self.config.method == EnsembleMethod.AVERAGE_VOTING:
            ensemble_preds, ensemble_confs, ensemble_probs = self._average_voting(
                cnn_predictions, cnn_confidences, ml_predictions, ml_confidences
            )
        elif self.config.method == EnsembleMethod.MAX_VOTING:
            ensemble_preds, ensemble_confs, ensemble_probs = self._max_voting(
                cnn_predictions, cnn_confidences, ml_predictions, ml_confidences
            )
        else:
            # Default to weighted voting
            ensemble_preds, ensemble_confs, ensemble_probs = self._weighted_voting(
                cnn_predictions, cnn_confidences, ml_predictions, ml_confidences
            )
        
        processing_time = time.time() - start_time
        
        # Create ensemble prediction results
        results = []
        current_weights = {
            'cnn': self.config.cnn_weight,
            'traditional_ml': self.config.traditional_ml_weight
        }
        
        if self.config.method == EnsembleMethod.DYNAMIC_WEIGHTING:
            current_weights['cnn'], current_weights['traditional_ml'] = self._calculate_dynamic_weights()
        
        for i in range(len(image_paths)):
            individual_preds = {
                'cnn': {
                    'prediction': cnn_predictions[i],
                    'confidence': cnn_confidences[i],
                    'weight': current_weights['cnn']
                },
                'traditional_ml': {
                    'prediction': ml_predictions[i],
                    'confidence': ml_confidences[i],
                    'weight': current_weights['traditional_ml']
                }
            }
            
            result = EnsemblePrediction(
                prediction=ensemble_preds[i],
                confidence=ensemble_confs[i],
                tampering_probability=ensemble_probs[i],
                individual_predictions=individual_preds,
                ensemble_method=self.config.method.value,
                processing_time=processing_time / len(image_paths),
                model_weights=current_weights.copy()
            )
            
            results.append(result)
        
        return results
    
    def predict_single(self, image_path: str) -> EnsemblePrediction:
        """
        Make ensemble prediction on a single image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Ensemble prediction result
        """
        results = self.predict([image_path])
        return results[0]
    
    def evaluate(
        self,
        test_paths: List[str],
        test_labels: List[int]
    ) -> Dict[str, Any]:
        """
        Evaluate ensemble model on test set.
        
        Args:
            test_paths: Test image paths
            test_labels: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Get ensemble predictions
        ensemble_results = self.predict(test_paths)
        ensemble_predictions = [r.prediction for r in ensemble_results]
        ensemble_probabilities = [r.tampering_probability for r in ensemble_results]
        
        # Get individual model predictions for comparison
        cnn_predictions, cnn_confidences = self._get_cnn_predictions(test_paths)
        ml_predictions, ml_confidences = self._get_traditional_ml_predictions(test_paths)
        
        # Calculate metrics for ensemble
        ensemble_metrics = self._calculate_metrics(test_labels, ensemble_predictions, ensemble_probabilities)
        
        # Calculate metrics for individual models
        cnn_metrics = self._calculate_metrics(test_labels, cnn_predictions, cnn_confidences)
        ml_metrics = self._calculate_metrics(test_labels, ml_predictions, ml_confidences)
        
        # Update performance tracking
        self._update_model_performance('ensemble', ensemble_metrics)
        self._update_model_performance('cnn', cnn_metrics)
        self._update_model_performance('traditional_ml', ml_metrics)
        
        return {
            'ensemble': ensemble_metrics,
            'cnn': cnn_metrics,
            'traditional_ml': ml_metrics,
            'performance_comparison': self._compare_model_performance(),
            'model_weights': {
                'cnn': self.config.cnn_weight,
                'traditional_ml': self.config.traditional_ml_weight
            }
        }
    
    def _calculate_metrics(
        self,
        true_labels: List[int],
        predictions: List[int],
        probabilities: List[float]
    ) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, predictions, average='weighted', zero_division=0)
        
        # Handle AUC calculation
        try:
            auc = roc_auc_score(true_labels, probabilities)
        except ValueError:
            auc = 0.5  # Default for cases with only one class
        
        cm = confusion_matrix(true_labels, predictions)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'confusion_matrix': cm.tolist(),
            'avg_confidence': np.mean(probabilities)
        }
    
    def _update_model_performance(self, model_name: str, metrics: Dict[str, float]) -> None:
        """Update model performance tracking."""
        if model_name in self.model_performance:
            perf = self.model_performance[model_name]
            perf.accuracy = metrics['accuracy']
            perf.precision = metrics['precision']
            perf.recall = metrics['recall']
            perf.f1_score = metrics['f1_score']
            perf.auc = metrics['auc']
            perf.avg_confidence = metrics['avg_confidence']
            perf.prediction_count += 1
            perf.last_updated = time.time()
    
    def _compare_model_performance(self) -> Dict[str, Any]:
        """Compare performance of different models."""
        comparison = {}
        
        for model_name, perf in self.model_performance.items():
            comparison[model_name] = {
                'accuracy': perf.accuracy,
                'f1_score': perf.f1_score,
                'auc': perf.auc,
                'prediction_count': perf.prediction_count
            }
        
        # Determine best performing model
        best_model = max(
            self.model_performance.keys(),
            key=lambda x: self.model_performance[x].f1_score
        )
        
        comparison['best_model'] = best_model
        comparison['performance_gap'] = {
            'ensemble_vs_cnn': self.model_performance['ensemble'].f1_score - self.model_performance['cnn'].f1_score,
            'ensemble_vs_ml': self.model_performance['ensemble'].f1_score - self.model_performance['traditional_ml'].f1_score
        }
        
        return comparison
    
    def update_weights(self, cnn_weight: float, traditional_ml_weight: float) -> None:
        """
        Update ensemble weights.
        
        Args:
            cnn_weight: Weight for CNN model
            traditional_ml_weight: Weight for traditional ML model
        """
        total_weight = cnn_weight + traditional_ml_weight
        if total_weight > 0:
            self.config.cnn_weight = cnn_weight / total_weight
            self.config.traditional_ml_weight = traditional_ml_weight / total_weight
        else:
            self.config.cnn_weight = 0.5
            self.config.traditional_ml_weight = 0.5
    
    def get_model_performance(self) -> Dict[str, ModelPerformance]:
        """Get current model performance metrics."""
        return self.model_performance.copy()
    
    def save_ensemble(self, filepath: str) -> None:
        """Save ensemble configuration and performance data."""
        ensemble_data = {
            'config': self.config,
            'model_performance': self.model_performance,
            'recent_predictions': self.recent_predictions[-100:]  # Save last 100 predictions
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(ensemble_data, f)
    
    def load_ensemble(self, filepath: str) -> None:
        """Load ensemble configuration and performance data."""
        with open(filepath, 'rb') as f:
            ensemble_data = pickle.load(f)
        
        self.config = ensemble_data['config']
        self.model_performance = ensemble_data['model_performance']
        self.recent_predictions = ensemble_data.get('recent_predictions', [])
    
    def add_ground_truth_feedback(
        self,
        image_path: str,
        ground_truth: int,
        ensemble_prediction: EnsemblePrediction
    ) -> None:
        """
        Add ground truth feedback for performance tracking.
        
        Args:
            image_path: Path to the image
            ground_truth: True label (0=valid, 1=tampered)
            ensemble_prediction: Ensemble prediction result
        """
        feedback_data = {
            'image_path': image_path,
            'ground_truth': ground_truth,
            'ensemble_prediction': ensemble_prediction.prediction,
            'ensemble_confidence': ensemble_prediction.confidence,
            'cnn_prediction': ensemble_prediction.individual_predictions['cnn']['prediction'],
            'ml_prediction': ensemble_prediction.individual_predictions['traditional_ml']['prediction'],
            'timestamp': time.time()
        }
        
        self.recent_predictions.append(feedback_data)
        
        # Keep only recent predictions within the window
        if len(self.recent_predictions) > self.config.performance_window * 2:
            self.recent_predictions = self.recent_predictions[-self.config.performance_window:]
    
    def get_model_selection_recommendation(self) -> Dict[str, Any]:
        """
        Get recommendation for model selection based on performance.
        
        Returns:
            Dictionary with model selection recommendations
        """
        if not self.config.enable_model_selection:
            return {'recommendation': 'ensemble', 'reason': 'Model selection disabled'}
        
        # Compare recent performance
        comparison = self._compare_model_performance()
        best_model = comparison['best_model']
        
        # Check if ensemble is significantly better
        ensemble_f1 = self.model_performance['ensemble'].f1_score
        cnn_f1 = self.model_performance['cnn'].f1_score
        ml_f1 = self.model_performance['traditional_ml'].f1_score
        
        improvement_threshold = 0.02  # 2% improvement threshold
        
        recommendations = {
            'recommended_model': best_model,
            'ensemble_f1': ensemble_f1,
            'cnn_f1': cnn_f1,
            'traditional_ml_f1': ml_f1,
            'performance_comparison': comparison
        }
        
        if ensemble_f1 > max(cnn_f1, ml_f1) + improvement_threshold:
            recommendations['reason'] = 'Ensemble shows significant improvement over individual models'
        elif cnn_f1 > ensemble_f1 + improvement_threshold:
            recommendations['reason'] = 'CNN model performs significantly better than ensemble'
            recommendations['recommended_model'] = 'cnn'
        elif ml_f1 > ensemble_f1 + improvement_threshold:
            recommendations['reason'] = 'Traditional ML model performs significantly better than ensemble'
            recommendations['recommended_model'] = 'traditional_ml'
        else:
            recommendations['reason'] = 'Performance differences are minimal, ensemble recommended for robustness'
        
        return recommendations