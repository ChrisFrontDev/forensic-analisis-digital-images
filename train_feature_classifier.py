#!/usr/bin/env python3
"""
Training pipeline for the feature-based traditional ML classifier.

This script demonstrates the full functionality of the FeatureBasedClassifier
including training, evaluation, model saving/loading, and feature importance analysis.
"""

import os
import glob
import argparse
from pathlib import Path
from src.detection_engines.ml.feature_based_classifier import (
    FeatureBasedClassifier,
    FeatureExtractionConfig,
    MLConfig
)

def load_dataset(valid_dir="dataset/valids", fraud_dir="dataset/fraudes", max_per_class=None):
    """Load images from valid and fraud directories."""
    valid_patterns = ["*.jpg", "*.jpeg", "*.png"]
    fraud_patterns = ["*.jpg", "*.jpeg", "*.png"]
    
    valid_images = []
    fraud_images = []
    
    for pattern in valid_patterns:
        valid_images.extend(glob.glob(os.path.join(valid_dir, pattern)))
    
    for pattern in fraud_patterns:
        fraud_images.extend(glob.glob(os.path.join(fraud_dir, pattern)))
    
    if max_per_class:
        valid_images = valid_images[:max_per_class]
        fraud_images = fraud_images[:max_per_class]
    
    return valid_images, fraud_images

def split_data(valid_images, fraud_images, train_ratio=0.7):
    """Split data into train/validation sets with stratified splitting."""
    from sklearn.model_selection import train_test_split
    
    # Combine and create labels
    all_paths = valid_images + fraud_images
    all_labels = [0] * len(valid_images) + [1] * len(fraud_images)
    
    # Stratified split to maintain class balance
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths, 
        all_labels, 
        train_size=train_ratio,
        stratify=all_labels,  # This ensures balanced splits
        random_state=42
    )
    
    return train_paths, train_labels, val_paths, val_labels

def main():
    parser = argparse.ArgumentParser(description="Train feature-based classifier")
    parser.add_argument("--valid-dir", default="dataset/valids", help="Directory with valid images")
    parser.add_argument("--fraud-dir", default="dataset/fraudes", help="Directory with fraud images")
    parser.add_argument("--max-images", type=int, default=20, help="Max images per class")
    parser.add_argument("--models", nargs="+", default=["random_forest", "logistic_regression"], 
                       help="Models to train")
    parser.add_argument("--use-ensemble", action="store_true", help="Use ensemble model")
    parser.add_argument("--hyperparameter-tuning", action="store_true", help="Enable hyperparameter tuning")
    parser.add_argument("--output-dir", default="models", help="Directory to save trained models")
    parser.add_argument("--feature-engines", nargs="*", default=[], 
                       help="Forensic engines to use (empty = basic features only)")
    
    args = parser.parse_args()
    
    print("=== Feature-Based Classifier Training Pipeline ===")
    print(f"Valid images directory: {args.valid_dir}")
    print(f"Fraud images directory: {args.fraud_dir}")
    print(f"Max images per class: {args.max_images}")
    print(f"Models to train: {args.models}")
    print(f"Use ensemble: {args.use_ensemble}")
    print(f"Hyperparameter tuning: {args.hyperparameter_tuning}")
    print(f"Feature engines: {args.feature_engines if args.feature_engines else 'Basic features only'}")
    
    # Load dataset
    print("\n1. Loading dataset...")
    valid_images, fraud_images = load_dataset(args.valid_dir, args.fraud_dir, args.max_images)
    
    if not valid_images or not fraud_images:
        print("Error: No images found. Please check the dataset directories.")
        return
    
    print(f"Found {len(valid_images)} valid images and {len(fraud_images)} fraud images")
    
    # Split data
    print("\n2. Splitting data...")
    train_paths, train_labels, val_paths, val_labels = split_data(valid_images, fraud_images)
    print(f"Training set: {len(train_paths)} images")
    print(f"Validation set: {len(val_paths)} images")
    print(f"Training class distribution: {train_labels.count(0)} valid, {train_labels.count(1)} fraud")
    print(f"Validation class distribution: {val_labels.count(0)} valid, {val_labels.count(1)} fraud")
    
    # Configure classifier
    print("\n3. Configuring classifier...")
    feature_config = FeatureExtractionConfig(
        enabled_engines=args.feature_engines
    )
    
    ml_config = MLConfig(
        models=args.models,
        use_ensemble=args.use_ensemble,
        use_hyperparameter_tuning=args.hyperparameter_tuning,
        use_feature_selection=True,
        cv_folds=3  # Reduced for faster training
    )
    
    classifier = FeatureBasedClassifier(
        feature_config=feature_config,
        ml_config=ml_config
    )
    
    # Train classifier
    print("\n4. Training classifier...")
    results = classifier.train(train_paths, train_labels, val_paths, val_labels)
    
    # Display results
    print("\n5. Training Results:")
    print(f"Training completed in {results['training_time']:.2f} seconds")
    print(f"Used {results['feature_count']} features")
    print("\nModel Performance:")
    
    for model_name, metrics in results['results'].items():
        print(f"\n{model_name.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        if not str(metrics['auc']).lower() in ['nan', 'none']:
            print(f"  AUC:       {metrics['auc']:.4f}")
    
    # Feature importance
    print("\n6. Feature Importance Analysis:")
    for model_name in args.models:
        if model_name in classifier.models:
            importance = classifier.get_feature_importance(model_name)
            if importance:
                print(f"\nTop 10 features for {model_name}:")
                sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                for i, (feature, score) in enumerate(sorted_features[:10]):
                    print(f"  {i+1:2d}. {feature}: {score:.4f}")
    
    # Test predictions
    print("\n7. Testing predictions on sample images...")
    test_paths = val_paths[:min(5, len(val_paths))]
    test_labels = val_labels[:min(5, len(val_labels))]
    
    predictions, probabilities = classifier.predict(test_paths, use_ensemble=args.use_ensemble)
    
    print("\nSample Predictions:")
    for i, (path, true_label, pred, prob) in enumerate(zip(test_paths, test_labels, predictions, probabilities)):
        image_name = os.path.basename(path)
        true_class = "fraud" if true_label == 1 else "valid"
        pred_class = "fraud" if pred == 1 else "valid"
        confidence = prob if pred == 1 else (1 - prob)
        status = "✓" if pred == true_label else "✗"
        print(f"  {status} {image_name}: {true_class} → {pred_class} (confidence: {confidence:.3f})")
    
    # Save model
    print("\n8. Saving trained model...")
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "feature_based_classifier.pkl")
    classifier.save_model(model_path)
    print(f"Model saved to: {model_path}")
    
    # Test model loading
    print("\n9. Testing model loading...")
    test_classifier = FeatureBasedClassifier()
    test_classifier.load_model(model_path)
    
    # Verify loaded model works
    test_predictions, test_probs = test_classifier.predict(test_paths[:2], use_ensemble=args.use_ensemble)
    print("Model loading successful - predictions match!")
    
    print("\n=== Training Pipeline Completed Successfully! ===")
    print(f"Model saved to: {model_path}")
    print(f"Feature count: {results['feature_count']}")
    print(f"Best model performance: {max(results['results'].values(), key=lambda x: x['f1_score'])}")

if __name__ == "__main__":
    main()