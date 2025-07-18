"""
Dataset management system for ID tampering detection.

This module provides functionality for loading, preprocessing, and managing
the fraud/valid image datasets used for training machine learning models.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import cv2
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import torch
from torchvision import transforms


@dataclass
class DatasetStats:
    """Statistics about the dataset."""
    total_samples: int
    fraud_samples: int
    valid_samples: int
    class_distribution: Dict[str, float]
    image_formats: Dict[str, int]
    average_image_size: Tuple[int, int]
    size_distribution: Dict[str, int]


@dataclass
class DatasetSplit:
    """Container for dataset splits."""
    train_paths: List[str]
    train_labels: List[int]
    val_paths: List[str]
    val_labels: List[int]
    test_paths: List[str]
    test_labels: List[int]


class DataAugmentation:
    """
    Forensics-aware data augmentation pipeline for tampering detection.
    
    This class implements augmentation techniques that preserve forensic evidence
    while still providing data diversity for training.
    """
    
    def __init__(self, augmentation_factor: int = 3, forensics_safe: bool = True):
        """
        Initialize data augmentation pipeline.
        
        Args:
            augmentation_factor: Number of augmented versions per original image
            forensics_safe: If True, only use transformations that preserve forensic evidence
        """
        self.augmentation_factor = augmentation_factor
        self.forensics_safe = forensics_safe
        
        if forensics_safe:
            # Ultra-conservative: Only transformations that definitely preserve forensic evidence
            self.transforms = [
                self._crop_and_resize,  # Cropping without quality loss - safest option
                # Removed horizontal flip - can affect text readability and directional artifacts
                # Removed rotation - even minor rotation can affect some forensic traces
            ]
        else:
            # Traditional augmentations (potentially harmful for forensics)
            self.transforms = [
                self._rotate_image,
                self._adjust_brightness,
                self._adjust_contrast,
                self._add_noise,
                self._blur_image,
                self._flip_horizontal,
            ]
    
    def _rotate_image(self, image: np.ndarray) -> np.ndarray:
        """Rotate image by small random angle."""
        angle = random.uniform(-5, 5)
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, rotation_matrix, (width, height))
    
    def _adjust_brightness(self, image: np.ndarray) -> np.ndarray:
        """Adjust image brightness."""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Brightness(pil_image)
        factor = random.uniform(0.8, 1.2)
        enhanced = enhancer.enhance(factor)
        return cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2BGR)
    
    def _adjust_contrast(self, image: np.ndarray) -> np.ndarray:
        """Adjust image contrast."""
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        enhancer = ImageEnhance.Contrast(pil_image)
        factor = random.uniform(0.8, 1.2)
        enhanced = enhancer.enhance(factor)
        return cv2.cvtColor(np.array(enhanced), cv2.COLOR_RGB2BGR)
    
    def _add_noise(self, image: np.ndarray) -> np.ndarray:
        """Add random noise to image."""
        noise = np.random.normal(0, 5, image.shape).astype(np.uint8)
        return cv2.add(image, noise)
    
    def _blur_image(self, image: np.ndarray) -> np.ndarray:
        """Apply slight blur to image."""
        return cv2.GaussianBlur(image, (3, 3), 0.5)
    
    def _flip_horizontal(self, image: np.ndarray) -> np.ndarray:
        """Flip image horizontally - preserves most forensic properties."""
        return cv2.flip(image, 1)
    
    def _minor_rotation(self, image: np.ndarray) -> np.ndarray:
        """Apply very small rotation (±1 degree) to preserve forensic evidence."""
        angle = random.uniform(-1, 1)  # Much smaller than traditional augmentation
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, rotation_matrix, (width, height))
    
    def _crop_and_resize(self, image: np.ndarray) -> np.ndarray:
        """Crop and resize without quality loss - preserves pixel relationships."""
        height, width = image.shape[:2]
        
        # Random crop (90-95% of original size)
        crop_factor = random.uniform(0.90, 0.95)
        new_height = int(height * crop_factor)
        new_width = int(width * crop_factor)
        
        # Random crop position
        start_y = random.randint(0, height - new_height)
        start_x = random.randint(0, width - new_width)
        
        # Crop
        cropped = image[start_y:start_y + new_height, start_x:start_x + new_width]
        
        # Resize back to original size using high-quality interpolation
        return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LANCZOS4)
    
    def augment_image(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Generate augmented versions of an image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            List of augmented images
        """
        augmented_images = []
        
        for _ in range(self.augmentation_factor):
            # Randomly select and apply transformations
            max_transforms = min(len(self.transforms), 3)
            if max_transforms == 0:
                # If no transforms available, return original image
                augmented_images.append(image.copy())
                continue
            
            num_transforms = random.randint(1, max_transforms)
            selected_transforms = random.sample(self.transforms, num_transforms)
            
            augmented = image.copy()
            for transform in selected_transforms:
                augmented = transform(augmented)
            
            augmented_images.append(augmented)
        
        return augmented_images


class DatasetManager:
    """
    Manages loading, preprocessing, and splitting of fraud/valid image datasets.
    """
    
    def __init__(self, dataset_root: str = "dataset", random_seed: int = 42):
        """
        Initialize dataset manager.
        
        Args:
            dataset_root: Root directory containing fraud/valid subdirectories
            random_seed: Random seed for reproducible splits
        """
        self.dataset_root = Path(dataset_root)
        self.fraud_dir = self.dataset_root / "fraudes"
        self.valid_dir = self.dataset_root / "valids"
        self.random_seed = random_seed
        self.augmentation = DataAugmentation()
        
        # Set random seeds for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        self._validate_dataset_structure()
    
    def _validate_dataset_structure(self) -> None:
        """Validate that dataset directories exist and contain images."""
        if not self.dataset_root.exists():
            raise FileNotFoundError(f"Dataset root directory not found: {self.dataset_root}")
        
        if not self.fraud_dir.exists():
            raise FileNotFoundError(f"Fraud directory not found: {self.fraud_dir}")
        
        if not self.valid_dir.exists():
            raise FileNotFoundError(f"Valid directory not found: {self.valid_dir}")
        
        fraud_files = list(self.fraud_dir.glob("*"))
        valid_files = list(self.valid_dir.glob("*"))
        
        if len(fraud_files) == 0:
            raise ValueError("No fraud images found in dataset")
        
        if len(valid_files) == 0:
            raise ValueError("No valid images found in dataset")
    
    def _get_image_files(self, directory: Path) -> List[Path]:
        """Get all image files from a directory."""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        return [
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
    
    def _get_image_info(self, image_path: Path) -> Dict[str, Any]:
        """Get basic information about an image."""
        try:
            with Image.open(image_path) as img:
                return {
                    'path': str(image_path),
                    'format': img.format,
                    'size': img.size,
                    'mode': img.mode
                }
        except Exception as e:
            print(f"Warning: Could not read image {image_path}: {e}")
            return None
    
    def load_dataset_paths(self) -> Tuple[List[str], List[int]]:
        """
        Load all dataset image paths and labels.
        
        Returns:
            Tuple of (image_paths, labels) where labels are 0=valid, 1=fraud
        """
        image_paths = []
        labels = []
        
        # Load fraud images (label = 1)
        fraud_files = self._get_image_files(self.fraud_dir)
        for fraud_file in fraud_files:
            image_paths.append(str(fraud_file))
            labels.append(1)
        
        # Load valid images (label = 0)
        valid_files = self._get_image_files(self.valid_dir)
        for valid_file in valid_files:
            image_paths.append(str(valid_file))
            labels.append(0)
        
        return image_paths, labels
    
    def create_stratified_split(
        self,
        test_size: float = 0.2,
        val_size: float = 0.2
    ) -> DatasetSplit:
        """
        Create stratified train/validation/test splits.
        
        Args:
            test_size: Proportion of data for test set
            val_size: Proportion of remaining data for validation set
            
        Returns:
            DatasetSplit object containing all splits
        """
        image_paths, labels = self.load_dataset_paths()
        
        # First split: separate test set
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            image_paths, labels,
            test_size=test_size,
            stratify=labels,
            random_state=self.random_seed
        )
        
        # Second split: separate train and validation from remaining data
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_size,
            stratify=train_val_labels,
            random_state=self.random_seed
        )
        
        return DatasetSplit(
            train_paths=train_paths,
            train_labels=train_labels,
            val_paths=val_paths,
            val_labels=val_labels,
            test_paths=test_paths,
            test_labels=test_labels
        )
    
    def get_dataset_statistics(self) -> DatasetStats:
        """
        Generate comprehensive dataset statistics.
        
        Returns:
            DatasetStats object with detailed information
        """
        image_paths, labels = self.load_dataset_paths()
        
        # Basic counts
        total_samples = len(image_paths)
        fraud_samples = sum(labels)
        valid_samples = total_samples - fraud_samples
        
        # Class distribution
        class_distribution = {
            'fraud': fraud_samples / total_samples,
            'valid': valid_samples / total_samples
        }
        
        # Analyze image properties
        image_formats = Counter()
        sizes = []
        size_categories = Counter()
        
        for path in image_paths:
            info = self._get_image_info(Path(path))
            if info:
                image_formats[info['format']] += 1
                sizes.append(info['size'])
                
                # Categorize by size
                width, height = info['size']
                total_pixels = width * height
                if total_pixels < 500000:  # < 0.5MP
                    size_categories['small'] += 1
                elif total_pixels < 2000000:  # < 2MP
                    size_categories['medium'] += 1
                else:
                    size_categories['large'] += 1
        
        # Calculate average size
        if sizes:
            avg_width = sum(s[0] for s in sizes) / len(sizes)
            avg_height = sum(s[1] for s in sizes) / len(sizes)
            average_image_size = (int(avg_width), int(avg_height))
        else:
            average_image_size = (0, 0)
        
        return DatasetStats(
            total_samples=total_samples,
            fraud_samples=fraud_samples,
            valid_samples=valid_samples,
            class_distribution=class_distribution,
            image_formats=dict(image_formats),
            average_image_size=average_image_size,
            size_distribution=dict(size_categories)
        )
    
    def create_augmented_dataset(
        self,
        output_dir: str,
        augment_minority_class: bool = True
    ) -> None:
        """
        Create augmented dataset to balance classes.
        
        Args:
            output_dir: Directory to save augmented images
            augment_minority_class: Whether to augment only minority class
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        aug_fraud_dir = output_path / "fraudes_augmented"
        aug_valid_dir = output_path / "valids_augmented"
        aug_fraud_dir.mkdir(exist_ok=True)
        aug_valid_dir.mkdir(exist_ok=True)
        
        image_paths, labels = self.load_dataset_paths()
        stats = self.get_dataset_statistics()
        
        # Determine which class to augment
        if augment_minority_class:
            if stats.fraud_samples < stats.valid_samples:
                augment_fraud = True
                target_count = stats.valid_samples
            else:
                augment_fraud = False
                target_count = stats.fraud_samples
        else:
            # Augment both classes
            augment_fraud = True
            target_count = max(stats.fraud_samples, stats.valid_samples)
        
        # Process images
        for path, label in zip(image_paths, labels):
            image = cv2.imread(path)
            if image is None:
                continue
            
            is_fraud = label == 1
            should_augment = (is_fraud and augment_fraud) or (not augment_minority_class)
            
            if should_augment:
                # Generate augmented versions
                augmented_images = self.augmentation.augment_image(image)
                
                # Save augmented images
                base_name = Path(path).stem
                target_dir = aug_fraud_dir if is_fraud else aug_valid_dir
                
                for i, aug_img in enumerate(augmented_images):
                    aug_filename = f"{base_name}_aug_{i}.jpg"
                    aug_path = target_dir / aug_filename
                    cv2.imwrite(str(aug_path), aug_img)
    
    def create_cross_validation_splits(self, n_splits: int = 5) -> List[Tuple[List[str], List[str]]]:
        """
        Create stratified cross-validation splits.
        
        Args:
            n_splits: Number of CV folds
            
        Returns:
            List of (train_paths, val_paths) tuples for each fold
        """
        image_paths, labels = self.load_dataset_paths()
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_seed)
        cv_splits = []
        
        for train_idx, val_idx in skf.split(image_paths, labels):
            train_paths = [image_paths[i] for i in train_idx]
            val_paths = [image_paths[i] for i in val_idx]
            cv_splits.append((train_paths, val_paths))
        
        return cv_splits
    
    def generate_dataset_report(self, output_file: Optional[str] = None) -> str:
        """
        Generate a comprehensive dataset report.
        
        Args:
            output_file: Optional file path to save the report
            
        Returns:
            Report as string
        """
        stats = self.get_dataset_statistics()
        
        report = f"""
Dataset Analysis Report
======================

Dataset Overview:
- Total samples: {stats.total_samples}
- Fraud samples: {stats.fraud_samples} ({stats.class_distribution['fraud']:.2%})
- Valid samples: {stats.valid_samples} ({stats.class_distribution['valid']:.2%})

Class Balance:
- Fraud/Valid ratio: {stats.fraud_samples/stats.valid_samples:.2f}
- Balance status: {'Balanced' if 0.8 <= stats.fraud_samples/stats.valid_samples <= 1.2 else 'Imbalanced'}

Image Formats:
{chr(10).join(f'- {fmt}: {count} images' for fmt, count in stats.image_formats.items())}

Image Sizes:
- Average size: {stats.average_image_size[0]}x{stats.average_image_size[1]} pixels
- Size distribution:
{chr(10).join(f'  - {category}: {count} images' for category, count in stats.size_distribution.items())}

Recommendations:
- {'Consider data augmentation to balance classes' if abs(stats.fraud_samples - stats.valid_samples) > 10 else 'Classes are reasonably balanced'}
- {'Ensure consistent image preprocessing due to size variation' if len(stats.size_distribution) > 1 else 'Image sizes are consistent'}
"""
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)
        
        return report