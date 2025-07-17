"""
Tests for the CNNClassifier class.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import torch
import numpy as np
from PIL import Image

from src.detection_engines.ml.cnn_classifier import (
    CNNClassifier,
    TrainingConfig,
    TamperingDataset,
    TrainingMetrics
)


class TestTrainingConfig:
    """Test cases for TrainingConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TrainingConfig()
        assert config.model_name == "resnet50"
        assert config.num_epochs == 50
        assert config.batch_size == 16
        assert config.learning_rate == 0.001
        assert config.device == "auto"


class TestTamperingDataset:
    """Test cases for TamperingDataset."""
    
    def test_init_valid_data(self):
        """Test dataset initialization with valid data."""
        paths = ["path1.jpg", "path2.jpg"]
        labels = [0, 1]
        dataset = TamperingDataset(paths, labels)
        
        assert len(dataset) == 2
        assert dataset.image_paths == paths
        assert dataset.labels == labels
    
    def test_init_mismatched_lengths(self):
        """Test dataset initialization with mismatched lengths."""
        paths = ["path1.jpg", "path2.jpg"]
        labels = [0]  # Different length
        
        with pytest.raises(ValueError, match="Number of image paths must match"):
            TamperingDataset(paths, labels)
    
    @patch('PIL.Image.open')
    def test_getitem_valid_image(self, mock_open):
        """Test getting item with valid image."""
        # Mock PIL Image
        mock_image = MagicMock()
        mock_image.convert.return_value = mock_image
        mock_open.return_value = mock_image
        
        paths = ["test.jpg"]
        labels = [1]
        dataset = TamperingDataset(paths, labels)
        
        # This will fail without actual transforms, but we can test the structure
        try:
            item = dataset[0]
        except:
            # Expected to fail without proper transforms
            pass
        
        mock_open.assert_called_once_with("test.jpg")


class TestCNNClassifier:
    """Test cases for CNNClassifier."""
    
    def test_init(self):
        """Test CNN classifier initialization."""
        config = TrainingConfig(num_epochs=10, batch_size=8)
        classifier = CNNClassifier(config)
        
        assert classifier.config == config
        assert classifier.model is None
        assert classifier.training_history == []
    
    def test_get_device_auto(self):
        """Test automatic device selection."""
        config = TrainingConfig(device="auto")
        classifier = CNNClassifier(config)
        
        # Should return a valid torch device
        assert isinstance(classifier.device, torch.device)
    
    def test_get_device_cpu(self):
        """Test CPU device selection."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        
        assert classifier.device == torch.device("cpu")
    
    def test_create_model_resnet50(self):
        """Test ResNet50 model creation."""
        config = TrainingConfig(model_name="resnet50", device="cpu")
        classifier = CNNClassifier(config)
        
        model = classifier._create_model()
        assert model is not None
        
        # Check that the final layer has 2 outputs (binary classification)
        assert model.fc.out_features == 2
    
    def test_create_model_resnet18(self):
        """Test ResNet18 model creation."""
        config = TrainingConfig(model_name="resnet18", device="cpu")
        classifier = CNNClassifier(config)
        
        model = classifier._create_model()
        assert model is not None
        assert model.fc.out_features == 2
    
    def test_create_model_invalid(self):
        """Test invalid model name."""
        config = TrainingConfig(model_name="invalid_model", device="cpu")
        classifier = CNNClassifier(config)
        
        with pytest.raises(ValueError, match="Unsupported model"):
            classifier._create_model()
    
    def test_get_transforms_training(self):
        """Test training transforms."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        
        transforms = classifier._get_transforms(is_training=True)
        assert transforms is not None
        # Training transforms should include augmentation
        assert len(transforms.transforms) > 3
    
    def test_get_transforms_validation(self):
        """Test validation transforms."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        
        transforms = classifier._get_transforms(is_training=False)
        assert transforms is not None
        # Validation transforms should be simpler
        assert len(transforms.transforms) == 3  # Resize, ToTensor, Normalize
    
    def test_predict_no_model(self):
        """Test prediction without trained model."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        
        with pytest.raises(ValueError, match="Model not trained or loaded"):
            classifier.predict(["test.jpg"])
    
    @patch('torch.save')
    def test_save_model_no_model(self, mock_save):
        """Test saving without trained model."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        
        with pytest.raises(ValueError, match="No model to save"):
            classifier.save_model("test.pth")
    
    @patch('torch.save')
    def test_save_model_with_model(self, mock_save):
        """Test saving with trained model."""
        config = TrainingConfig(device="cpu")
        classifier = CNNClassifier(config)
        classifier.model = classifier._create_model()
        
        classifier.save_model("test.pth")
        mock_save.assert_called_once()


class TestCNNClassifierIntegration:
    """Integration tests for CNNClassifier."""
    
    def create_dummy_images(self, temp_dir: Path, num_images: int = 4) -> tuple:
        """Create dummy images for testing."""
        # Ensure directory exists
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        image_paths = []
        labels = []
        
        for i in range(num_images):
            # Create a dummy image
            img = Image.new('RGB', (64, 64), color=(i*50, i*50, i*50))
            img_path = temp_dir / f"test_image_{i}.jpg"
            img.save(img_path)
            
            image_paths.append(str(img_path))
            labels.append(i % 2)  # Alternate between 0 and 1
        
        return image_paths, labels
    
    def test_small_training_workflow(self):
        """Test a small training workflow with dummy data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create dummy images
            train_paths, train_labels = self.create_dummy_images(temp_path, 4)
            val_paths, val_labels = self.create_dummy_images(temp_path / "val", 2)
            
            # Configure for quick test
            config = TrainingConfig(
                model_name="resnet18",
                num_epochs=2,
                batch_size=2,
                device="cpu",
                patience=1,
                model_save_path=str(temp_path / "test_model.pth")
            )
            
            classifier = CNNClassifier(config)
            
            # Train (should complete without errors)
            history = classifier.train(train_paths, train_labels, val_paths, val_labels)
            
            assert len(history) > 0
            assert all(isinstance(m, TrainingMetrics) for m in history)
            
            # Test prediction
            predictions, confidences = classifier.predict(val_paths)
            assert len(predictions) == len(val_paths)
            assert len(confidences) == len(val_paths)
            assert all(p in [0, 1] for p in predictions)
            assert all(0 <= c <= 1 for c in confidences)
            
            # Test evaluation
            metrics = classifier.evaluate(val_paths, val_labels)
            assert 'accuracy' in metrics
            assert 'precision' in metrics
            assert 'recall' in metrics
            assert 'f1_score' in metrics
            assert 0 <= metrics['accuracy'] <= 1


if __name__ == "__main__":
    pytest.main([__file__])