"""
Tests for feature-based traditional ML classifier.
"""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
import numpy as np
import pandas as pd
from PIL import Image
import cv2

from src.detection_engines.ml.feature_based_classifier import (
    FeatureBasedClassifier,
    FeatureExtractor,
    FeatureExtractionConfig,
    MLConfig
)


class TestFeatureExtractor:
    """Test feature extraction functionality."""
    
    @pytest.fixture
    def temp_images(self):
        """Create temporary test images."""
        temp_dir = tempfile.mkdtemp()
        
        # Create test images
        valid_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        tampered_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        valid_path = os.path.join(temp_dir, "valid.jpg")
        tampered_path = os.path.join(temp_dir, "tampered.jpg")
        
        cv2.imwrite(valid_path, valid_image)
        cv2.imwrite(tampered_path, tampered_image)
        
        yield [valid_path, tampered_path]
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    def test_feature_extractor_initialization(self):
        """Test feature extractor initialization."""
        config = FeatureExtractionConfig()
        extractor = FeatureExtractor(config)
        
        assert extractor.config == config
        assert len(extractor.engines) > 0
    
    def test_basic_image_features(self, temp_images):
        """Test basic image feature extraction."""
        config = FeatureExtractionConfig(enabled_engines=[])  # No forensic engines
        extractor = FeatureExtractor(config)
        
        features = extractor._extract_basic_image_features(temp_images[0])
        
        # Check that basic features are extracted
        expected_features = [
            'width', 'height', 'aspect_ratio', 'total_pixels',
            'mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b',
            'edge_density', 'texture_variance'
        ]
        
        for feature in expected_features:
            assert feature in features
            # Accept both Python and numpy numeric types
            import numbers
            assert isinstance(features[feature], (numbers.Number, np.number))
    
    def test_feature_extraction_single_image(self, temp_images):
        """Test feature extraction from single image."""
        config = FeatureExtractionConfig()
        extractor = FeatureExtractor(config)
        
        features = extractor.extract_features(temp_images[0])
        
        # Should have basic features plus forensic engine features
        assert len(features) > 10
        
        # Accept both Python and numpy numeric types for flexibility
        # The feature extractor uses np.float32 for ML optimization, but we should
        # accept any numeric type to be robust against different engine outputs
        import numbers
        assert all(isinstance(v, (numbers.Number, np.number)) for v in features.values())
        
        # Test conversion to Python types (for serialization/API use)
        # This converts np.float32 -> Python float (float64) when needed
        python_features = extractor.to_python_types(features)
        assert all(isinstance(v, float) for v in python_features.values())
        assert len(python_features) == len(features)
    
    def test_feature_extraction_batch(self, temp_images):
        """Test batch feature extraction."""
        config = FeatureExtractionConfig()
        extractor = FeatureExtractor(config)
        
        features_df = extractor.extract_features_batch(temp_images)
        
        assert isinstance(features_df, pd.DataFrame)
        assert len(features_df) == len(temp_images)
        assert 'image_path' in features_df.columns
        
        # Check that features are numeric
        numeric_columns = [col for col in features_df.columns if col != 'image_path']
        for col in numeric_columns:
            assert features_df[col].dtype in ['float64', 'int64', 'float32', 'int32']


class TestFeatureBasedClassifier:
    """Test feature-based classifier functionality."""
    
    @pytest.fixture
    def temp_dataset(self):
        """Create temporary dataset for testing."""
        temp_dir = tempfile.mkdtemp()
        
        # Create test images
        valid_images = []
        tampered_images = []
        
        for i in range(5):
            # Valid images (more uniform)
            valid_img = np.random.randint(100, 150, (50, 50, 3), dtype=np.uint8)
            valid_path = os.path.join(temp_dir, f"valid_{i}.jpg")
            cv2.imwrite(valid_path, valid_img)
            valid_images.append(valid_path)
            
            # Tampered images (more random)
            tampered_img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
            tampered_path = os.path.join(temp_dir, f"tampered_{i}.jpg")
            cv2.imwrite(tampered_path, tampered_img)
            tampered_images.append(tampered_path)
        
        # Create labels
        all_paths = valid_images + tampered_images
        all_labels = [0] * len(valid_images) + [1] * len(tampered_images)
        
        yield all_paths, all_labels
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    def test_classifier_initialization(self):
        """Test classifier initialization."""
        classifier = FeatureBasedClassifier()
        
        assert classifier.feature_config is not None
        assert classifier.ml_config is not None
        assert classifier.feature_extractor is not None
        assert len(classifier.models) == 0
    
    def test_model_creation(self):
        """Test ML model creation."""
        ml_config = MLConfig(models=['random_forest', 'logistic_regression'])
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        
        models = classifier._create_models()
        
        assert 'random_forest' in models
        assert 'logistic_regression' in models
        assert len(models) == 2
    
    def test_hyperparameter_grids(self):
        """Test hyperparameter grid creation."""
        classifier = FeatureBasedClassifier()
        grids = classifier._get_hyperparameter_grids()
        
        assert 'random_forest' in grids
        assert 'svm' in grids
        assert 'logistic_regression' in grids
        
        # Check that grids have proper structure
        for model_name, grid in grids.items():
            assert isinstance(grid, dict)
            assert len(grid) > 0
    
    def test_training_basic(self, temp_dataset):
        """Test basic training functionality."""
        all_paths, all_labels = temp_dataset
        
        # Split data ensuring both classes in both splits
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        # Configure for fast training
        ml_config = MLConfig(
            models=['random_forest'],
            use_ensemble=False,
            use_hyperparameter_tuning=False,
            cv_folds=2
        )
        
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        
        # Train
        results = classifier.train(train_paths, train_labels, val_paths, val_labels)
        
        assert 'results' in results
        assert 'random_forest' in results['results']
        assert 'accuracy' in results['results']['random_forest']
        assert 'training_time' in results
        assert len(classifier.models) > 0
    
    def test_prediction(self, temp_dataset):
        """Test prediction functionality."""
        all_paths, all_labels = temp_dataset
        
        # Quick training setup ensuring both classes in both splits
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        ml_config = MLConfig(
            models=['random_forest'],
            use_ensemble=False,
            use_hyperparameter_tuning=False
        )
        
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        classifier.train(train_paths, train_labels, val_paths, val_labels)
        
        # Test prediction
        test_paths = all_paths[:2]
        predictions, probabilities = classifier.predict(test_paths, use_ensemble=False)
        
        assert len(predictions) == len(test_paths)
        assert len(probabilities) == len(test_paths)
        assert all(p in [0, 1] for p in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)
    
    def test_evaluation(self, temp_dataset):
        """Test model evaluation."""
        all_paths, all_labels = temp_dataset
        
        # Quick training setup ensuring both classes in both splits
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        ml_config = MLConfig(
            models=['random_forest'],
            use_ensemble=False,
            use_hyperparameter_tuning=False
        )
        
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        classifier.train(train_paths, train_labels, val_paths, val_labels)
        
        # Test evaluation
        eval_results = classifier.evaluate(val_paths, val_labels, use_ensemble=False)
        
        expected_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        for metric in expected_metrics:
            assert metric in eval_results
            assert isinstance(eval_results[metric], (int, float))
        
        assert 'confusion_matrix' in eval_results
        assert 'classification_report' in eval_results
    
    def test_ensemble_training(self, temp_dataset):
        """Test ensemble model training."""
        all_paths, all_labels = temp_dataset
        
        # Ensure both classes are in both splits by interleaving
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        ml_config = MLConfig(
            models=['random_forest', 'logistic_regression'],
            use_ensemble=True,
            use_hyperparameter_tuning=False
        )
        
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        results = classifier.train(train_paths, train_labels, val_paths, val_labels)
        
        assert classifier.ensemble_model is not None
        assert 'ensemble' in results['results']
        
        # Test ensemble prediction
        predictions, probabilities = classifier.predict(val_paths[:2], use_ensemble=True)
        assert len(predictions) == 2
        assert len(probabilities) == 2
    
    def test_model_save_load(self, temp_dataset):
        """Test model saving and loading."""
        all_paths, all_labels = temp_dataset
        
        # Ensure both classes in both splits
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        ml_config = MLConfig(
            models=['random_forest'],
            use_ensemble=False,
            use_hyperparameter_tuning=False
        )
        
        # Train original classifier
        classifier1 = FeatureBasedClassifier(ml_config=ml_config)
        classifier1.train(train_paths, train_labels, val_paths, val_labels)
        
        # Save model
        temp_model_path = tempfile.mktemp(suffix='.pkl')
        classifier1.save_model(temp_model_path)
        
        # Load model in new classifier
        classifier2 = FeatureBasedClassifier()
        classifier2.load_model(temp_model_path)
        
        # Test that loaded model works
        predictions1, probs1 = classifier1.predict(val_paths[:2], use_ensemble=False)
        predictions2, probs2 = classifier2.predict(val_paths[:2], use_ensemble=False)
        
        assert predictions1 == predictions2
        # Allow for some variation in probabilities due to model randomness
        np.testing.assert_array_almost_equal(probs1, probs2, decimal=1)
        
        # Cleanup
        os.unlink(temp_model_path)
    
    def test_feature_importance(self, temp_dataset):
        """Test feature importance extraction."""
        all_paths, all_labels = temp_dataset
        
        # Ensure both classes in both splits
        train_paths = all_paths[::2]  # Take every other image
        train_labels = all_labels[::2]
        val_paths = all_paths[1::2]   # Take the remaining images
        val_labels = all_labels[1::2]
        
        ml_config = MLConfig(
            models=['random_forest'],
            use_ensemble=False,
            use_hyperparameter_tuning=False
        )
        
        classifier = FeatureBasedClassifier(ml_config=ml_config)
        classifier.train(train_paths, train_labels, val_paths, val_labels)
        
        # Test feature importance
        importance = classifier.get_feature_importance('random_forest')
        
        assert isinstance(importance, dict)
        assert len(importance) > 0
        assert all(isinstance(v, (int, float)) for v in importance.values())
    
    def test_error_handling(self):
        """Test error handling for edge cases."""
        classifier = FeatureBasedClassifier()
        
        # Test prediction without training
        with pytest.raises(ValueError):
            classifier.predict(['nonexistent.jpg'])
        
        # Test with invalid image paths
        config = FeatureExtractionConfig()
        extractor = FeatureExtractor(config)
        
        # Should handle missing files gracefully
        features = extractor.extract_features('nonexistent.jpg')
        assert isinstance(features, dict)  # Should return empty dict or basic features


if __name__ == "__main__":
    pytest.main([__file__])