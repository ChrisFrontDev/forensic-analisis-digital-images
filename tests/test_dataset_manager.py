"""
Tests for the DatasetManager class.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.detection_engines.ml.dataset_manager import (
    DatasetManager,
    DataAugmentation,
    DatasetStats,
    DatasetSplit
)


class TestDatasetManager:
    """Test cases for DatasetManager class."""
    
    def test_init_with_valid_dataset(self):
        """Test initialization with valid dataset structure."""
        manager = DatasetManager()
        assert manager.dataset_root == Path("dataset")
        assert manager.fraud_dir == Path("dataset/fraudes")
        assert manager.valid_dir == Path("dataset/valids")
        assert manager.random_seed == 42
    
    @patch('src.detection_engines.ml.dataset_manager.DatasetManager._validate_dataset_structure')
    def test_init_with_custom_path(self, mock_validate):
        """Test initialization with custom dataset path."""
        mock_validate.return_value = None
        manager = DatasetManager(dataset_root="custom_dataset", random_seed=123)
        assert manager.dataset_root == Path("custom_dataset")
        assert manager.random_seed == 123
    
    def test_load_dataset_paths(self):
        """Test loading dataset paths and labels."""
        manager = DatasetManager()
        paths, labels = manager.load_dataset_paths()
        
        # Check that we have both paths and labels
        assert len(paths) > 0
        assert len(labels) > 0
        assert len(paths) == len(labels)
        
        # Check that we have both fraud (1) and valid (0) labels
        assert 0 in labels  # valid images
        assert 1 in labels  # fraud images
        
        # Check that all paths exist
        for path in paths:
            assert Path(path).exists()
    
    def test_create_stratified_split(self):
        """Test stratified dataset splitting."""
        manager = DatasetManager()
        split = manager.create_stratified_split(test_size=0.2, val_size=0.2)
        
        assert isinstance(split, DatasetSplit)
        
        # Check that all splits have data
        assert len(split.train_paths) > 0
        assert len(split.val_paths) > 0
        assert len(split.test_paths) > 0
        
        # Check that labels match paths
        assert len(split.train_paths) == len(split.train_labels)
        assert len(split.val_paths) == len(split.val_labels)
        assert len(split.test_paths) == len(split.test_labels)
        
        # Check that splits don't overlap
        all_train = set(split.train_paths)
        all_val = set(split.val_paths)
        all_test = set(split.test_paths)
        
        assert len(all_train.intersection(all_val)) == 0
        assert len(all_train.intersection(all_test)) == 0
        assert len(all_val.intersection(all_test)) == 0
    
    def test_get_dataset_statistics(self):
        """Test dataset statistics generation."""
        manager = DatasetManager()
        stats = manager.get_dataset_statistics()
        
        assert isinstance(stats, DatasetStats)
        assert stats.total_samples > 0
        assert stats.fraud_samples > 0
        assert stats.valid_samples > 0
        assert stats.total_samples == stats.fraud_samples + stats.valid_samples
        
        # Check class distribution sums to 1
        assert abs(sum(stats.class_distribution.values()) - 1.0) < 1e-6
        
        # Check that we have image format information
        assert len(stats.image_formats) > 0
        
        # Check average image size is reasonable
        assert stats.average_image_size[0] > 0
        assert stats.average_image_size[1] > 0
    
    def test_create_cross_validation_splits(self):
        """Test cross-validation splits creation."""
        manager = DatasetManager()
        cv_splits = manager.create_cross_validation_splits(n_splits=3)
        
        assert len(cv_splits) == 3
        
        for train_paths, val_paths in cv_splits:
            assert len(train_paths) > 0
            assert len(val_paths) > 0
            
            # Check no overlap between train and validation
            assert len(set(train_paths).intersection(set(val_paths))) == 0
    
    def test_generate_dataset_report(self):
        """Test dataset report generation."""
        manager = DatasetManager()
        report = manager.generate_dataset_report()
        
        assert isinstance(report, str)
        assert "Dataset Analysis Report" in report
        assert "Total samples:" in report
        assert "Fraud samples:" in report
        assert "Valid samples:" in report
        assert "Image Formats:" in report


class TestDataAugmentation:
    """Test cases for DataAugmentation class."""
    
    def test_init(self):
        """Test DataAugmentation initialization."""
        aug = DataAugmentation(augmentation_factor=5)
        assert aug.augmentation_factor == 5
        assert len(aug.transforms) > 0
    
    @patch('cv2.imread')
    def test_augment_image(self, mock_imread):
        """Test image augmentation."""
        # Mock image data
        import numpy as np
        mock_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        mock_imread.return_value = mock_image
        
        aug = DataAugmentation(augmentation_factor=2)
        augmented = aug.augment_image(mock_image)
        
        assert len(augmented) == 2
        for aug_img in augmented:
            assert aug_img.shape == mock_image.shape
            assert aug_img.dtype == mock_image.dtype


class TestDatasetManagerIntegration:
    """Integration tests for DatasetManager with real dataset."""
    
    def test_full_workflow(self):
        """Test complete dataset management workflow."""
        manager = DatasetManager()
        
        # Load dataset
        paths, labels = manager.load_dataset_paths()
        assert len(paths) > 0
        
        # Get statistics
        stats = manager.get_dataset_statistics()
        assert stats.total_samples == len(paths)
        
        # Create splits
        split = manager.create_stratified_split()
        total_split_samples = (
            len(split.train_paths) + 
            len(split.val_paths) + 
            len(split.test_paths)
        )
        assert total_split_samples == len(paths)
        
        # Generate report
        report = manager.generate_dataset_report()
        assert len(report) > 0
    
    def test_reproducibility(self):
        """Test that splits are reproducible with same random seed."""
        manager1 = DatasetManager(random_seed=42)
        manager2 = DatasetManager(random_seed=42)
        
        split1 = manager1.create_stratified_split()
        split2 = manager2.create_stratified_split()
        
        assert split1.train_paths == split2.train_paths
        assert split1.val_paths == split2.val_paths
        assert split1.test_paths == split2.test_paths


if __name__ == "__main__":
    pytest.main([__file__])