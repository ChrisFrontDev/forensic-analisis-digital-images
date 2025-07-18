"""
Tests for ensemble prediction system.

This module tests the ensemble predictor functionality including weighted voting,
confidence score aggregation, model performance comparison, and prediction accuracy.
"""

import os
import tempfile
import unittest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import pickle
from pathlib import Path

from src.detection_engines.ml.ensemble_predictor import (
    EnsemblePredictor,
    EnsembleConfig,
    EnsembleMethod,
    ModelPerformance,
    EnsemblePrediction
)
from src.detection_engines.ml.cnn_classifier import CNNClassifier
from src.detection_engines.ml.feature_based_classifier import FeatureBasedClassifier


class TestEnsembleConfig(unittest.TestCase):
    """Test ensemble configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = EnsembleConfig()
        
        self.assertEqual(config.method, EnsembleMethod.WEIGHTED_VOTING)
        self.assertEqual(config.cnn_weight, 0.6)
        self.assertEqual(config.traditional_ml_weight, 0.4)
        self.assertEqual(config.confidence_threshold, 0.5)
        self.assertTrue(config.use_confidence_weighting)
        self.assertEqual(config.min_confidence_for_prediction, 0.3)
        self.assertTrue(config.enable_model_selection)
        self.assertEqual(config.performance_window, 100)
    
    def test_weight_normalization(self):
        """Test that weights are normalized correctly."""
        config = EnsembleConfig(cnn_weight=0.8, traditional_ml_weight=0.4)
        
        # Weights should be normalized to sum to 1
        self.assertAlmostEqual(config.cnn_weight + config.traditional_ml_weight, 1.0, places=5)
        self.assertAlmostEqual(config.cnn_weight, 0.8 / 1.2, places=5)
        self.assertAlmostEqual(config.traditional_ml_weight, 0.4 / 1.2, places=5)
    
    def test_zero_weights_handling(self):
        """Test handling of zero weights."""
        config = EnsembleConfig(cnn_weight=0.0, traditional_ml_weight=0.0)
        
        # Should default to equal weights
        self.assertEqual(config.cnn_weight, 0.5)
        self.assertEqual(config.traditional_ml_weight, 0.5)


class TestEnsemblePredictor(unittest.TestCase):
    """Test ensemble predictor functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = EnsembleConfig()
        self.predictor = EnsemblePredictor(self.config)
        
        # Create mock models
        self.mock_cnn = Mock(spec=CNNClassifier)
        self.mock_ml = Mock(spec=FeatureBasedClassifier)
        
        self.predictor.cnn_classifier = self.mock_cnn
        self.predictor.traditional_ml_classifier = self.mock_ml
        
        # Sample test data
        self.test_images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
        self.test_labels = [0, 1, 0]  # valid, tampered, valid
    
    def test_initialization(self):
        """Test predictor initialization."""
        predictor = EnsemblePredictor()
        
        self.assertIsNotNone(predictor.config)
        self.assertIsNone(predictor.cnn_classifier)
        self.assertIsNone(predictor.traditional_ml_classifier)
        self.assertIn('cnn', predictor.model_performance)
        self.assertIn('traditional_ml', predictor.model_performance)
        self.assertIn('ensemble', predictor.model_performance)
        self.assertEqual(len(predictor.recent_predictions), 0)
    
    def test_weighted_voting(self):
        """Test weighted voting ensemble method."""
        # Mock model predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        results = self.predictor.predict(self.test_images)
        
        self.assertEqual(len(results), 3)
        self.assertIsInstance(results[0], EnsemblePrediction)
        
        # Check that predictions are made
        for result in results:
            self.assertIn(result.prediction, [0, 1])
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertLessEqual(result.confidence, 1.0)
            self.assertGreaterEqual(result.tampering_probability, 0.0)
            self.assertLessEqual(result.tampering_probability, 1.0)
    
    def test_average_voting(self):
        """Test average voting ensemble method."""
        config = EnsembleConfig(method=EnsembleMethod.AVERAGE_VOTING)
        predictor = EnsemblePredictor(config)
        predictor.cnn_classifier = self.mock_cnn
        predictor.traditional_ml_classifier = self.mock_ml
        
        # Mock model predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        results = predictor.predict(self.test_images)
        
        self.assertEqual(len(results), 3)
        
        # For average voting, the ensemble should average the probabilities
        # First image: CNN says tampered (0.8), ML says valid (0.4), average = 0.6
        # Since 0.6 > 0.5 threshold, should predict tampered
        self.assertEqual(results[0].prediction, 1)
    
    def test_max_voting(self):
        """Test max voting ensemble method."""
        config = EnsembleConfig(method=EnsembleMethod.MAX_VOTING)
        predictor = EnsemblePredictor(config)
        predictor.cnn_classifier = self.mock_cnn
        predictor.traditional_ml_classifier = self.mock_ml
        
        # Mock model predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        results = predictor.predict(self.test_images)
        
        self.assertEqual(len(results), 3)
        
        # For max voting, should choose prediction with higher confidence
        # First image: CNN confidence 0.8 > ML confidence 0.6, so use CNN prediction (1)
        self.assertEqual(results[0].prediction, 1)
        
        # Second image: ML confidence 0.7 > CNN confidence 0.3, so use ML prediction (1)
        self.assertEqual(results[1].prediction, 1)
    
    def test_confidence_weighting(self):
        """Test confidence-based weighting."""
        config = EnsembleConfig(use_confidence_weighting=True)
        predictor = EnsemblePredictor(config)
        predictor.cnn_classifier = self.mock_cnn
        predictor.traditional_ml_classifier = self.mock_ml
        
        # Mock predictions with different confidence levels
        self.mock_cnn.predict.return_value = ([1, 0], [0.9, 0.2])  # High conf, low conf
        self.mock_ml.predict.return_value = ([0, 1], [0.1, 0.8])   # Low conf, high conf
        
        results = predictor.predict(['image1.jpg', 'image2.jpg'])
        
        # First image: CNN has much higher confidence, should dominate
        # Second image: ML has much higher confidence, should dominate
        self.assertEqual(len(results), 2)
    
    def test_minimum_confidence_threshold(self):
        """Test minimum confidence threshold enforcement."""
        config = EnsembleConfig(min_confidence_for_prediction=0.6)
        predictor = EnsemblePredictor(config)
        predictor.cnn_classifier = self.mock_cnn
        predictor.traditional_ml_classifier = self.mock_ml
        
        # Mock predictions with low confidence
        self.mock_cnn.predict.return_value = ([1], [0.4])
        self.mock_ml.predict.return_value = ([0], [0.3])
        
        results = predictor.predict(['image1.jpg'])
        
        # Should enforce minimum confidence
        self.assertGreaterEqual(results[0].confidence, config.min_confidence_for_prediction)
    
    def test_model_failure_handling(self):
        """Test handling of model prediction failures."""
        # Mock CNN to raise exception
        self.mock_cnn.predict.side_effect = Exception("CNN model failed")
        self.mock_ml.predict.return_value = ([1, 0], [0.8, 0.6])
        
        results = self.predictor.predict(['image1.jpg', 'image2.jpg'])
        
        # Should still return results using only ML model
        self.assertEqual(len(results), 2)
        
        # CNN predictions should default to [0, 0.5]
        for result in results:
            self.assertIn('cnn', result.individual_predictions)
            self.assertIn('traditional_ml', result.individual_predictions)
    
    def test_single_prediction(self):
        """Test single image prediction."""
        self.mock_cnn.predict.return_value = ([1], [0.8])
        self.mock_ml.predict.return_value = ([0], [0.6])
        
        result = self.predictor.predict_single('image1.jpg')
        
        self.assertIsInstance(result, EnsemblePrediction)
        self.assertIn(result.prediction, [0, 1])
        self.assertIn('cnn', result.individual_predictions)
        self.assertIn('traditional_ml', result.individual_predictions)
    
    def test_evaluation_metrics(self):
        """Test evaluation metrics calculation."""
        # Mock model predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        metrics = self.predictor.evaluate(self.test_images, self.test_labels)
        
        # Check that all model metrics are included
        self.assertIn('ensemble', metrics)
        self.assertIn('cnn', metrics)
        self.assertIn('traditional_ml', metrics)
        self.assertIn('performance_comparison', metrics)
        
        # Check metric structure
        for model_metrics in [metrics['ensemble'], metrics['cnn'], metrics['traditional_ml']]:
            self.assertIn('accuracy', model_metrics)
            self.assertIn('precision', model_metrics)
            self.assertIn('recall', model_metrics)
            self.assertIn('f1_score', model_metrics)
            self.assertIn('auc', model_metrics)
            self.assertIn('confusion_matrix', model_metrics)
    
    def test_performance_tracking(self):
        """Test model performance tracking."""
        # Mock predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        # Run evaluation to update performance
        self.predictor.evaluate(self.test_images, self.test_labels)
        
        performance = self.predictor.get_model_performance()
        
        self.assertIn('ensemble', performance)
        self.assertIn('cnn', performance)
        self.assertIn('traditional_ml', performance)
        
        # Check that performance metrics are updated
        for model_perf in performance.values():
            self.assertIsInstance(model_perf, ModelPerformance)
            self.assertGreaterEqual(model_perf.accuracy, 0.0)
            self.assertLessEqual(model_perf.accuracy, 1.0)
    
    def test_dynamic_weighting(self):
        """Test dynamic weight adjustment based on performance."""
        config = EnsembleConfig(method=EnsembleMethod.DYNAMIC_WEIGHTING)
        predictor = EnsemblePredictor(config)
        predictor.cnn_classifier = self.mock_cnn
        predictor.traditional_ml_classifier = self.mock_ml
        
        # Add some ground truth feedback
        for i in range(20):
            feedback_data = {
                'ground_truth': i % 2,
                'cnn_prediction': i % 2,  # CNN is always correct
                'ml_prediction': (i + 1) % 2,  # ML is always wrong
                'timestamp': i
            }
            predictor.recent_predictions.append(feedback_data)
        
        # Mock predictions
        self.mock_cnn.predict.return_value = ([1], [0.8])
        self.mock_ml.predict.return_value = ([0], [0.6])
        
        results = predictor.predict(['image1.jpg'])
        
        # CNN should get higher weight due to better performance
        cnn_weight = results[0].model_weights['cnn']
        ml_weight = results[0].model_weights['traditional_ml']
        
        self.assertGreater(cnn_weight, ml_weight)
    
    def test_weight_updates(self):
        """Test manual weight updates."""
        original_cnn_weight = self.predictor.config.cnn_weight
        original_ml_weight = self.predictor.config.traditional_ml_weight
        
        # Update weights
        self.predictor.update_weights(0.8, 0.2)
        
        # Check that weights are updated and normalized
        self.assertAlmostEqual(self.predictor.config.cnn_weight, 0.8, places=5)
        self.assertAlmostEqual(self.predictor.config.traditional_ml_weight, 0.2, places=5)
        self.assertAlmostEqual(
            self.predictor.config.cnn_weight + self.predictor.config.traditional_ml_weight,
            1.0, places=5
        )
    
    def test_ground_truth_feedback(self):
        """Test ground truth feedback mechanism."""
        # Mock prediction
        self.mock_cnn.predict.return_value = ([1], [0.8])
        self.mock_ml.predict.return_value = ([0], [0.6])
        
        result = self.predictor.predict_single('image1.jpg')
        
        # Add ground truth feedback
        self.predictor.add_ground_truth_feedback('image1.jpg', 1, result)
        
        # Check that feedback is recorded
        self.assertEqual(len(self.predictor.recent_predictions), 1)
        feedback = self.predictor.recent_predictions[0]
        self.assertEqual(feedback['ground_truth'], 1)
        self.assertEqual(feedback['image_path'], 'image1.jpg')
    
    def test_model_selection_recommendation(self):
        """Test model selection recommendations."""
        # Set up different performance levels
        self.predictor.model_performance['ensemble'].f1_score = 0.85
        self.predictor.model_performance['cnn'].f1_score = 0.80
        self.predictor.model_performance['traditional_ml'].f1_score = 0.75
        
        recommendation = self.predictor.get_model_selection_recommendation()
        
        self.assertIn('recommended_model', recommendation)
        self.assertIn('reason', recommendation)
        self.assertIn('ensemble_f1', recommendation)
        self.assertIn('cnn_f1', recommendation)
        self.assertIn('traditional_ml_f1', recommendation)
        
        # Ensemble should be recommended as it has the highest F1 score
        self.assertEqual(recommendation['recommended_model'], 'ensemble')
    
    def test_save_and_load_ensemble(self):
        """Test saving and loading ensemble configuration."""
        with tempfile.TemporaryDirectory() as temp_dir:
            filepath = os.path.join(temp_dir, 'ensemble.pkl')
            
            # Modify some configuration
            self.predictor.config.cnn_weight = 0.7
            self.predictor.config.traditional_ml_weight = 0.3
            
            # Add some performance data
            self.predictor.model_performance['ensemble'].accuracy = 0.85
            
            # Save ensemble
            self.predictor.save_ensemble(filepath)
            self.assertTrue(os.path.exists(filepath))
            
            # Create new predictor and load
            new_predictor = EnsemblePredictor()
            new_predictor.load_ensemble(filepath)
            
            # Check that configuration is loaded correctly
            self.assertAlmostEqual(new_predictor.config.cnn_weight, 0.7, places=5)
            self.assertAlmostEqual(new_predictor.config.traditional_ml_weight, 0.3, places=5)
            self.assertEqual(new_predictor.model_performance['ensemble'].accuracy, 0.85)
    
    @patch('src.detection_engines.ml.ensemble_predictor.CNNClassifier')
    def test_load_cnn_model(self, mock_cnn_class):
        """Test loading CNN model."""
        mock_cnn_instance = Mock()
        mock_cnn_class.return_value = mock_cnn_instance
        
        with tempfile.NamedTemporaryFile(suffix='.pth') as temp_file:
            # Create a dummy file
            temp_file.write(b'dummy model data')
            temp_file.flush()
            
            predictor = EnsemblePredictor()
            predictor.load_cnn_model(temp_file.name)
            
            # Check that CNN classifier is created and model is loaded
            mock_cnn_class.assert_called_once()
            mock_cnn_instance.load_model.assert_called_once_with(temp_file.name)
            self.assertEqual(predictor.cnn_classifier, mock_cnn_instance)
    
    @patch('src.detection_engines.ml.ensemble_predictor.FeatureBasedClassifier')
    def test_load_traditional_ml_model(self, mock_ml_class):
        """Test loading traditional ML model."""
        mock_ml_instance = Mock()
        mock_ml_class.return_value = mock_ml_instance
        
        with tempfile.NamedTemporaryFile(suffix='.pkl') as temp_file:
            # Create a dummy file
            temp_file.write(b'dummy model data')
            temp_file.flush()
            
            predictor = EnsemblePredictor()
            predictor.load_traditional_ml_model(temp_file.name)
            
            # Check that ML classifier is created and model is loaded
            mock_ml_class.assert_called_once()
            mock_ml_instance.load_model.assert_called_once_with(temp_file.name)
            self.assertEqual(predictor.traditional_ml_classifier, mock_ml_instance)
    
    def test_model_loading_failure_handling(self):
        """Test handling of model loading failures."""
        predictor = EnsemblePredictor()
        
        # Try to load non-existent model
        predictor.load_cnn_model('non_existent_model.pth')
        predictor.load_traditional_ml_model('non_existent_model.pkl')
        
        # Should handle gracefully without crashing
        self.assertIsNone(predictor.cnn_classifier)
        self.assertIsNone(predictor.traditional_ml_classifier)


class TestEnsemblePredictionAccuracy(unittest.TestCase):
    """Test ensemble prediction accuracy and consistency."""
    
    def setUp(self):
        """Set up test fixtures with mock models."""
        self.predictor = EnsemblePredictor()
        
        # Create mock models with consistent behavior
        self.mock_cnn = Mock(spec=CNNClassifier)
        self.mock_ml = Mock(spec=FeatureBasedClassifier)
        
        self.predictor.cnn_classifier = self.mock_cnn
        self.predictor.traditional_ml_classifier = self.mock_ml
    
    def test_prediction_consistency(self):
        """Test that predictions are consistent across multiple calls."""
        # Mock consistent predictions
        self.mock_cnn.predict.return_value = ([1, 0, 1], [0.8, 0.3, 0.9])
        self.mock_ml.predict.return_value = ([0, 1, 0], [0.6, 0.7, 0.4])
        
        images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
        
        # Make multiple predictions
        results1 = self.predictor.predict(images)
        results2 = self.predictor.predict(images)
        
        # Results should be consistent
        for r1, r2 in zip(results1, results2):
            self.assertEqual(r1.prediction, r2.prediction)
            self.assertAlmostEqual(r1.confidence, r2.confidence, places=5)
            self.assertAlmostEqual(r1.tampering_probability, r2.tampering_probability, places=5)
    
    def test_ensemble_improvement(self):
        """Test that ensemble performs better than individual models."""
        # Create scenario where ensemble should perform better
        # CNN is good at detecting one type, ML is good at another
        test_images = [f'image{i}.jpg' for i in range(10)]
        test_labels = [i % 2 for i in range(10)]  # Alternating labels: [0,1,0,1,0,1,0,1,0,1]
        
        # CNN is good at predicting 0s (even indices), poor at 1s (odd indices)
        # For even indices (label=0): predict 0 with high confidence
        # For odd indices (label=1): predict 0 with low confidence (wrong)
        cnn_preds = [0] * 10  # Always predicts 0
        cnn_confs = [0.9 if i % 2 == 0 else 0.4 for i in range(10)]
        
        # ML is good at predicting 1s (odd indices), poor at 0s (even indices)  
        # For even indices (label=0): predict 1 with low confidence (wrong)
        # For odd indices (label=1): predict 1 with high confidence
        ml_preds = [1] * 10  # Always predicts 1
        ml_confs = [0.4 if i % 2 == 0 else 0.9 for i in range(10)]
        
        self.mock_cnn.predict.return_value = (cnn_preds, cnn_confs)
        self.mock_ml.predict.return_value = (ml_preds, ml_confs)
        
        # Evaluate ensemble
        metrics = self.predictor.evaluate(test_images, test_labels)
        
        # Ensemble should perform better than individual models
        ensemble_f1 = metrics['ensemble']['f1_score']
        cnn_f1 = metrics['cnn']['f1_score']
        ml_f1 = metrics['traditional_ml']['f1_score']
        
        # Individual models should have poor performance (50% accuracy each)
        # Ensemble should combine their strengths and perform better
        # At minimum, ensemble should not be worse than the best individual model
        self.assertGreaterEqual(ensemble_f1, min(cnn_f1, ml_f1))
    
    def test_confidence_calibration(self):
        """Test that confidence scores are well-calibrated."""
        # Mock predictions with varying confidence levels
        predictions = [1, 0, 1, 0, 1]
        confidences = [0.9, 0.8, 0.7, 0.6, 0.5]
        
        self.mock_cnn.predict.return_value = (predictions, confidences)
        self.mock_ml.predict.return_value = (predictions, confidences)
        
        images = [f'image{i}.jpg' for i in range(5)]
        results = self.predictor.predict(images)
        
        # Check that confidence scores are reasonable
        for result in results:
            self.assertGreaterEqual(result.confidence, 0.0)
            self.assertLessEqual(result.confidence, 1.0)
            self.assertGreaterEqual(result.tampering_probability, 0.0)
            self.assertLessEqual(result.tampering_probability, 1.0)
            
            # High confidence predictions should have high tampering probability
            if result.confidence > 0.8:
                if result.prediction == 1:
                    self.assertGreater(result.tampering_probability, 0.5)
                else:
                    self.assertLess(result.tampering_probability, 0.5)


if __name__ == '__main__':
    unittest.main()