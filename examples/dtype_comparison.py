#!/usr/bin/env python3
"""
Demonstration of np.float32 vs np.float64 benefits for ML feature extraction.

This example shows the memory and performance differences between different
numeric types when working with image features.
"""

import numpy as np
import time
import sys
from typing import Dict, Any

def create_sample_features(n_samples: int = 1000, n_features: int = 50) -> Dict[str, Any]:
    """Create sample feature data to demonstrate dtype differences."""
    
    # Simulate typical image features (values between 0-255 for pixel stats)
    raw_data = np.random.uniform(0, 255, (n_samples, n_features))
    
    return {
        'float64': raw_data.astype(np.float64),
        'float32': raw_data.astype(np.float32),
        'float16': raw_data.astype(np.float16),  # For comparison
    }

def analyze_memory_usage(features: Dict[str, np.ndarray]) -> None:
    """Analyze memory usage of different dtypes."""
    print("MEMORY USAGE COMPARISON:")
    print("=" * 40)
    
    for dtype_name, data in features.items():
        memory_mb = data.nbytes / (1024 * 1024)
        print(f"{dtype_name:>8}: {memory_mb:.2f} MB ({data.nbytes:,} bytes)")
    
    # Calculate savings
    float64_size = features['float64'].nbytes
    float32_size = features['float32'].nbytes
    savings_percent = ((float64_size - float32_size) / float64_size) * 100
    
    print(f"\nfloat32 saves {savings_percent:.1f}% memory vs float64")
    print()

def analyze_precision(features: Dict[str, np.ndarray]) -> None:
    """Analyze precision differences."""
    print("PRECISION COMPARISON:")
    print("=" * 40)
    
    # Test with a typical image feature value
    test_value = 123.456789012345
    
    for dtype_name, data in features.items():
        dtype = data.dtype
        converted = dtype.type(test_value)
        print(f"{dtype_name:>8}: {converted} (dtype: {dtype})")
    
    print(f"\nOriginal: {test_value}")
    print("Note: float32 precision (~7 digits) is sufficient for image features")
    print()

def analyze_performance(features: Dict[str, np.ndarray]) -> None:
    """Analyze performance differences."""
    print("PERFORMANCE COMPARISON:")
    print("=" * 40)
    
    # Test common ML operations
    operations = {
        'mean': lambda x: np.mean(x, axis=1),
        'std': lambda x: np.std(x, axis=1),
        'sum': lambda x: np.sum(x, axis=1),
        'dot_product': lambda x: np.dot(x, x.T)[:100, :100],  # Limit size for speed
    }
    
    results = {}
    
    for dtype_name, data in features.items():
        results[dtype_name] = {}
        
        for op_name, operation in operations.items():
            # Warm up
            _ = operation(data)
            
            # Time the operation
            start_time = time.time()
            for _ in range(10):  # Run multiple times for better measurement
                result = operation(data)
            end_time = time.time()
            
            avg_time = (end_time - start_time) / 10
            results[dtype_name][op_name] = avg_time
    
    # Display results
    for op_name in operations.keys():
        print(f"\n{op_name.upper()}:")
        for dtype_name in features.keys():
            time_ms = results[dtype_name][op_name] * 1000
            print(f"  {dtype_name:>8}: {time_ms:.2f} ms")
    
    print()

def demonstrate_ml_compatibility() -> None:
    """Demonstrate ML framework compatibility."""
    print("ML FRAMEWORK COMPATIBILITY:")
    print("=" * 40)
    
    # Create sample data
    data_f32 = np.random.random((100, 10)).astype(np.float32)
    data_f64 = np.random.random((100, 10)).astype(np.float64)
    
    try:
        import torch
        tensor_f32 = torch.from_numpy(data_f32)
        tensor_f64 = torch.from_numpy(data_f64)
        print(f"PyTorch default dtype: {torch.get_default_dtype()}")
        print(f"float32 tensor dtype: {tensor_f32.dtype}")
        print(f"float64 tensor dtype: {tensor_f64.dtype}")
    except ImportError:
        print("PyTorch not available")
    
    try:
        import tensorflow as tf
        tf_f32 = tf.constant(data_f32)
        tf_f64 = tf.constant(data_f64)
        print(f"TensorFlow float32: {tf_f32.dtype}")
        print(f"TensorFlow float64: {tf_f64.dtype}")
    except ImportError:
        print("TensorFlow not available")
    
    # Scikit-learn works with both but prefers float32 for memory efficiency
    from sklearn.ensemble import RandomForestClassifier
    labels = np.random.randint(0, 2, 100)
    
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(data_f32, labels)  # Works efficiently with float32
    print("Scikit-learn: Works efficiently with both, but float32 saves memory")
    print()

def main():
    """Run the dtype comparison demonstration."""
    print("NumPy Dtype Comparison for ML Feature Extraction")
    print("=" * 60)
    print()
    
    # Create sample data (1000 images, 50 features each)
    print("Creating sample dataset (1000 images × 50 features)...")
    features = create_sample_features(1000, 50)
    print()
    
    # Analyze different aspects
    analyze_memory_usage(features)
    analyze_precision(features)
    analyze_performance(features)
    demonstrate_ml_compatibility()
    
    print("RECOMMENDATION:")
    print("=" * 40)
    print("Use np.float32 for ML feature extraction because:")
    print("✅ 50% memory savings vs float64")
    print("✅ Compatible with all major ML frameworks")
    print("✅ Sufficient precision for image features")
    print("✅ Better performance and cache utilization")
    print("✅ Industry standard for ML pipelines")
    print()
    print("Use to_python_types() only when serialization is required!")

if __name__ == "__main__":
    main()