#!/usr/bin/env python3
"""
Demo script for the ensemble prediction system.

This script demonstrates how to use the EnsemblePredictor to combine CNN and
traditional ML results for ID tampering detection.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.detection_engines.ml.ensemble_predictor import (
    EnsemblePredictor,
    EnsembleConfig,
    EnsembleMethod
)


def demo_ensemble_predictor():
    """Demonstrate ensemble predictor functionality."""
    print("=== Ensemble Predictor Demo ===\n")
    
    # 1. Create ensemble configuration
    print("1. Creating ensemble configuration...")
    config = EnsembleConfig(
        method=EnsembleMethod.WEIGHTED_VOTING,
        cnn_weight=0.6,
        traditional_ml_weight=0.4,
        confidence_threshold=0.5,
        use_confidence_weighting=True
    )
    print(f"   Method: {config.method.value}")
    print(f"   CNN Weight: {config.cnn_weight}")
    print(f"   Traditional ML Weight: {config.traditional_ml_weight}")
    print(f"   Confidence Threshold: {config.confidence_threshold}")
    print()
    
    # 2. Initialize ensemble predictor
    print("2. Initializing ensemble predictor...")
    predictor = EnsemblePredictor(config)
    print("   Ensemble predictor initialized")
    print(f"   Available models: CNN={predictor.cnn_classifier is not None}, ML={predictor.traditional_ml_classifier is not None}")
    print()
    
    # 3. Show different ensemble methods
    print("3. Demonstrating different ensemble methods...")
    methods = [
        EnsembleMethod.WEIGHTED_VOTING,
        EnsembleMethod.AVERAGE_VOTING,
        EnsembleMethod.MAX_VOTING,
        EnsembleMethod.DYNAMIC_WEIGHTING
    ]
    
    for method in methods:
        print(f"   - {method.value}: Combines predictions using {method.value.replace('_', ' ')}")
    print()
    
    # 4. Show model performance tracking
    print("4. Model performance tracking...")
    performance = predictor.get_model_performance()
    for model_name, perf in performance.items():
        print(f"   {model_name}:")
        print(f"     Accuracy: {perf.accuracy:.3f}")
        print(f"     F1 Score: {perf.f1_score:.3f}")
        print(f"     Predictions: {perf.prediction_count}")
    print()
    
    # 5. Show configuration options
    print("5. Configuration options...")
    print("   Ensemble Methods:")
    for method in EnsembleMethod:
        print(f"     - {method.value}")
    print()
    print("   Key Parameters:")
    print("     - cnn_weight: Weight for CNN model predictions")
    print("     - traditional_ml_weight: Weight for traditional ML predictions")
    print("     - confidence_threshold: Threshold for tampering classification")
    print("     - use_confidence_weighting: Use confidence scores to adjust weights")
    print("     - min_confidence_for_prediction: Minimum confidence threshold")
    print("     - enable_model_selection: Enable automatic model selection")
    print()
    
    # 6. Show model selection recommendations
    print("6. Model selection recommendations...")
    # Set some example performance metrics
    predictor.model_performance['ensemble'].f1_score = 0.87
    predictor.model_performance['cnn'].f1_score = 0.82
    predictor.model_performance['traditional_ml'].f1_score = 0.79
    
    recommendation = predictor.get_model_selection_recommendation()
    print(f"   Recommended model: {recommendation['recommended_model']}")
    print(f"   Reason: {recommendation['reason']}")
    print(f"   Performance comparison:")
    print(f"     Ensemble F1: {recommendation['ensemble_f1']:.3f}")
    print(f"     CNN F1: {recommendation['cnn_f1']:.3f}")
    print(f"     Traditional ML F1: {recommendation['traditional_ml_f1']:.3f}")
    print()
    
    # 7. Show usage example
    print("7. Usage example...")
    print("   # Initialize ensemble predictor")
    print("   config = EnsembleConfig(method=EnsembleMethod.WEIGHTED_VOTING)")
    print("   predictor = EnsemblePredictor(config)")
    print()
    print("   # Load trained models")
    print("   predictor.load_cnn_model('models/cnn_classifier.pth')")
    print("   predictor.load_traditional_ml_model('models/feature_classifier.pkl')")
    print()
    print("   # Make predictions")
    print("   results = predictor.predict(['image1.jpg', 'image2.jpg'])")
    print("   for result in results:")
    print("       print(f'Prediction: {result.prediction}, Confidence: {result.confidence:.3f}')")
    print()
    print("   # Evaluate on test set")
    print("   metrics = predictor.evaluate(test_images, test_labels)")
    print("   print(f'Ensemble F1 Score: {metrics[\"ensemble\"][\"f1_score\"]:.3f}')")
    print()
    
    print("=== Demo Complete ===")


def show_ensemble_benefits():
    """Show the benefits of ensemble prediction."""
    print("\n=== Benefits of Ensemble Prediction ===\n")
    
    benefits = [
        "Improved Accuracy: Combines strengths of different models",
        "Robustness: Reduces impact of individual model failures",
        "Confidence Calibration: Better confidence score estimation",
        "Adaptability: Dynamic weighting based on performance",
        "Transparency: Individual model contributions are tracked",
        "Flexibility: Multiple combination methods available"
    ]
    
    for i, benefit in enumerate(benefits, 1):
        print(f"{i}. {benefit}")
    
    print("\n=== Use Cases ===\n")
    
    use_cases = [
        "High-stakes fraud detection where accuracy is critical",
        "Systems requiring explainable AI with method transparency",
        "Scenarios with varying image types and tampering methods",
        "Production systems needing robust performance",
        "Research applications comparing different approaches"
    ]
    
    for i, use_case in enumerate(use_cases, 1):
        print(f"{i}. {use_case}")
    
    print()


if __name__ == "__main__":
    demo_ensemble_predictor()
    show_ensemble_benefits()