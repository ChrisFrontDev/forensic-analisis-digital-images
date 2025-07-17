"""
CNN-based classifier for ID tampering detection.

This module implements a deep learning classifier using PyTorch with transfer learning
from pre-trained vision models, specifically fine-tuned for ID document tampering detection.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class TrainingConfig:
    """Configuration for CNN training."""
    model_name: str = "resnet50"
    num_epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    patience: int = 10  # Early stopping patience
    min_delta: float = 0.001  # Minimum improvement for early stopping
    device: str = "auto"  # "auto", "cpu", or "cuda"
    save_best_model: bool = True
    model_save_path: str = "models/cnn_classifier.pth"
    forensics_safe_augmentation: bool = True  # Use forensics-aware augmentation


@dataclass
class TrainingMetrics:
    """Training metrics container."""
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float


class TamperingDataset(Dataset):
    """PyTorch Dataset for tampering detection."""
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[transforms.Compose] = None
    ):
        """
        Initialize dataset.
        
        Args:
            image_paths: List of image file paths
            labels: List of labels (0=valid, 1=tampered)
            transform: Optional image transformations
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
        if len(image_paths) != len(labels):
            raise ValueError("Number of image paths must match number of labels")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get item by index."""
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            # If image can't be loaded, create a black image
            print(f"Warning: Could not load image {image_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


class CNNClassifier:
    """
    CNN-based classifier for tampering detection using transfer learning.
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize CNN classifier.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = self._get_device()
        self.model = None
        self.training_history = []
        
        # Create model save directory
        os.makedirs(os.path.dirname(config.model_save_path), exist_ok=True)
    
    def _get_device(self) -> torch.device:
        """Get the appropriate device for training."""
        if self.config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            return torch.device(self.config.device)
    
    def _create_model(self) -> nn.Module:
        """Create the CNN model with transfer learning."""
        if self.config.model_name == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, 2)  # Binary classification
        
        elif self.config.model_name == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, 2)
        
        elif self.config.model_name == "efficientnet_b0":
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, 2)
        
        elif self.config.model_name == "vgg16":
            model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_features, 2)
        
        else:
            raise ValueError(f"Unsupported model: {self.config.model_name}")
        
        return model.to(self.device)
    
    def _get_transforms(self, is_training: bool = True, forensics_safe: bool = True) -> transforms.Compose:
        """Get image transformations for training or validation."""
        if is_training:
            if forensics_safe:
                # Forensics-safe augmentation - preserves tampering evidence
                return transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(p=0.5),  # Preserves most forensic properties
                    # Removed: RandomRotation, ColorJitter - these can mask tampering artifacts
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                # Traditional augmentation (potentially harmful for forensics)
                return transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.RandomCrop(224),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
        else:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def _create_data_loaders(
        self,
        train_paths: List[str],
        train_labels: List[int],
        val_paths: List[str],
        val_labels: List[int]
    ) -> Tuple[DataLoader, DataLoader]:
        """Create training and validation data loaders."""
        
        # Create datasets
        train_dataset = TamperingDataset(
            train_paths, train_labels, 
            self._get_transforms(is_training=True, forensics_safe=self.config.forensics_safe_augmentation)
        )
        val_dataset = TamperingDataset(
            val_paths, val_labels, self._get_transforms(is_training=False)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device.type == "cuda" else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == "cuda" else False
        )
        
        return train_loader, val_loader
    
    def _train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples
        
        return epoch_loss, epoch_accuracy
    
    def _validate_epoch(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float, float, float, float]:
        """Validate for one epoch."""
        model.eval()
        running_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        val_loss = running_loss / len(val_loader)
        val_accuracy = accuracy_score(all_labels, all_predictions)
        val_precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
        
        return val_loss, val_accuracy, val_precision, val_recall, val_f1
    
    def train(
        self,
        train_paths: List[str],
        train_labels: List[int],
        val_paths: List[str],
        val_labels: List[int]
    ) -> List[TrainingMetrics]:
        """
        Train the CNN classifier.
        
        Args:
            train_paths: Training image paths
            train_labels: Training labels
            val_paths: Validation image paths
            val_labels: Validation labels
            
        Returns:
            List of training metrics for each epoch
        """
        print(f"Training CNN classifier on {self.device}")
        print(f"Training samples: {len(train_paths)}")
        print(f"Validation samples: {len(val_paths)}")
        
        # Create model
        self.model = self._create_model()
        
        # Create data loaders
        train_loader, val_loader = self._create_data_loaders(
            train_paths, train_labels, val_paths, val_labels
        )
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        
        # Training loop
        self.training_history = []
        
        for epoch in range(self.config.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_accuracy = self._train_epoch(
                self.model, train_loader, criterion, optimizer
            )
            
            # Validate
            val_loss, val_accuracy, val_precision, val_recall, val_f1 = self._validate_epoch(
                self.model, val_loader, criterion
            )
            
            # Update learning rate
            scheduler.step(val_loss)
            
            # Record metrics
            metrics = TrainingMetrics(
                epoch=epoch + 1,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                val_precision=val_precision,
                val_recall=val_recall,
                val_f1=val_f1
            )
            self.training_history.append(metrics)
            
            # Print progress
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{self.config.num_epochs} ({epoch_time:.2f}s)")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
            print(f"  Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, Val F1: {val_f1:.4f}")
            
            # Early stopping and model saving
            if val_loss < best_val_loss - self.config.min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                
                if self.config.save_best_model:
                    self.save_model(self.config.model_save_path)
                    print(f"  Saved best model (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                
            if patience_counter >= self.config.patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        
        return self.training_history
    
    def predict(self, image_paths: List[str]) -> Tuple[List[int], List[float]]:
        """
        Make predictions on images.
        
        Args:
            image_paths: List of image paths to predict
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        self.model.eval()
        predictions = []
        confidence_scores = []
        
        transform = self._get_transforms(is_training=False)
        
        with torch.no_grad():
            for image_path in image_paths:
                try:
                    # Load and preprocess image
                    image = Image.open(image_path).convert('RGB')
                    image_tensor = transform(image).unsqueeze(0).to(self.device)
                    
                    # Make prediction
                    outputs = self.model(image_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    predictions.append(predicted.item())
                    confidence_scores.append(confidence.item())
                    
                except Exception as e:
                    print(f"Warning: Could not process image {image_path}: {e}")
                    predictions.append(0)  # Default to valid
                    confidence_scores.append(0.5)  # Low confidence
        
        return predictions, confidence_scores
    
    def evaluate(
        self,
        test_paths: List[str],
        test_labels: List[int]
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Args:
            test_paths: Test image paths
            test_labels: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions, confidence_scores = self.predict(test_paths)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        precision = precision_score(test_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(test_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(test_labels, predictions, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, predictions)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'avg_confidence': np.mean(confidence_scores)
        }
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'training_history': self.training_history
        }, filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Update config if needed
        if 'config' in checkpoint:
            self.config = checkpoint['config']
        
        # Create and load model
        self.model = self._create_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load training history if available
        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']
    
    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """Plot training history."""
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot plot training history.")
            return
            
        if not self.training_history:
            print("No training history available")
            return
        
        epochs = [m.epoch for m in self.training_history]
        train_losses = [m.train_loss for m in self.training_history]
        val_losses = [m.val_loss for m in self.training_history]
        train_accuracies = [m.train_accuracy for m in self.training_history]
        val_accuracies = [m.val_accuracy for m in self.training_history]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(epochs, train_losses, label='Train Loss')
        ax1.plot(epochs, val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(epochs, train_accuracies, label='Train Accuracy')
        ax2.plot(epochs, val_accuracies, label='Val Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()