#!/usr/bin/env python3
"""
Demo script to test the feature-based classifier with real images.
"""

import os
import glob
from src.detection_engines.ml.feature_based_classifier import (
    FeatureBasedClassifier,
    FeatureExtractionConfig,
    MLConfig
)

def main():
    print("Testing Feature-Based Classifier with real images...")
    
    # Get some real images from the dataset
    valid_images = glob.glob("dataset/valids/*.jpg")[:3] + glob.glob("dataset/valids/*.jpeg")[:3]
    fraud_images = glob.glob("dataset/fraudes/*.jpg")[:3] + glob.glob("dataset/fraudes/*.jpeg")[:3]
    
    if not valid_images or not fraud_images:
        print("No images found in dataset. Please check dataset directory.")
        return
    
    print(f"Found {len(valid_images)} valid images and {len(fraud_images)} fraud images")
    
    # Prepare data
    all_paths = valid_images + fraud_images
    all_labels = [0] * len(valid_images) + [1] * len(fraud_images)
    
    # Split data
    split_idx = len(all_paths) // 2
    train_paths = all_paths[:split_idx]
    train_labels = all_labels[:split_idx]
    val_paths = all_paths[split_idx:]
    val_labels = all_labels[split_idx:]
    
    print(f"Training with {len(train_paths)} images, validating with {len(val_paths)} images")
    
    # Configure for fast training
    feature_config = FeatureExtractionConfig(
        # Disable forensic engines that are failing for now
        enabled_engines=[]  # Use only basic image features
    )
    
    ml_config = MLConfig(
        models=['random_forest'],
        use_ensemble=False,
        use_hyperparameter_tuning=False,
        use_feature_selection=True
    )
    
    # Create and train classifier
    classifier = FeatureBasedClassifier(
        feature_config=feature_config,
        ml_config=ml_config
    )
    
    print("Training classifier...")
    results = classifier.train(train_paths, train_labels, val_paths, val_labels)
    
    print("\nTraining Results:")
    for model_name, metrics in results['results'].items():
        print(f"{model_name}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1 Score: {metrics['f1_score']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
    
    print(f"\nTraining completed in {results['training_time']:.2f} seconds")
    print(f"Used {results['feature_count']} features")
    
    # Test prediction on a few images
    print("\nTesting predictions...")
    test_paths = all_paths[:2]
    test_labels = all_labels[:2]
    
    predictions, probabilities = classifier.predict(test_paths, use_ensemble=False)
    
    for i, (path, true_label, pred, prob) in enumerate(zip(test_paths, test_labels, predictions, probabilities)):
        image_name = os.path.basename(path)
        true_class = "fraud" if true_label == 1 else "valid"
        pred_class = "fraud" if pred == 1 else "valid"
        print(f"Image {i+1}: {image_name}")
        print(f"  True: {true_class}, Predicted: {pred_class}, Confidence: {prob:.4f}")
    
    print("\nDemo completed successfully!")

if __name__ == "__main__":
    main()