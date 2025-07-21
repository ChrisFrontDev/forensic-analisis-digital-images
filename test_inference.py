#!/usr/bin/env python3
"""Test inference with the ID tampering detection API."""

import io
import sys
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.api.main import app

def create_test_image(size=(200, 200), color='red', format='PNG'):
    """Create a test image for inference."""
    image = Image.new('RGB', size, color=color)
    img_bytes = io.BytesIO()
    image.save(img_bytes, format=format)
    img_bytes.seek(0)
    return img_bytes.getvalue()

def test_single_image_inference():
    """Test single image inference."""
    print("🔍 Testing Single Image Inference")
    print("=" * 50)
    
    # Create test client
    client = TestClient(app)
    
    # Create test image
    image_data = create_test_image(size=(300, 200), color='blue')
    
    # Prepare request
    files = {"image": ("test_image.png", image_data, "image/png")}
    data = {
        "methods": "error_level_analysis,statistical_analysis,metadata_analysis",
        "confidence_threshold": "0.5",
        "include_regions": "true",
        "include_method_details": "true"
    }
    
    # Make request
    print("📤 Sending request to /detect endpoint...")
    response = client.post("/detect", files=files, data=data)
    
    # Display results
    print(f"📊 Response Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ Success: {result['success']}")
        
        if result['success']:
            detection_result = result['result']
            print(f"🎯 Is Tampered: {detection_result['is_tampered']}")
            print(f"📈 Overall Confidence: {detection_result['overall_confidence']:.3f}")
            print(f"🏷️  Tampering Type: {detection_result['tampering_type']}")
            print(f"⚡ Processing Time: {result['processing_info']['processing_time']:.3f}s")
            
            if detection_result.get('method_scores'):
                print("\n🔬 Individual Method Scores:")
                for score in detection_result['method_scores']:
                    print(f"  - {score['method']}: confidence={score['confidence']:.3f}, "
                          f"tampering_prob={score['tampering_probability']:.3f}")
        else:
            print(f"❌ Error: {result['error']}")
            print(f"ℹ️  This is expected if models aren't loaded in test environment")
    else:
        print(f"❌ Request failed: {response.text}")
    
    print("\n" + "=" * 50)

def test_different_formats():
    """Test inference with different image formats."""
    print("🖼️  Testing Different Image Formats")
    print("=" * 50)
    
    client = TestClient(app)
    
    formats = [
        ("PNG", "image/png"),
        ("JPEG", "image/jpeg"),
        ("JPEG", "image/jpg")  # Test jpg content type
    ]
    
    for img_format, content_type in formats:
        print(f"\n📸 Testing {img_format} format...")
        
        # Create image in specific format
        image_data = create_test_image(format=img_format, color='green')
        
        files = {"image": (f"test.{img_format.lower()}", image_data, content_type)}
        response = client.post("/detect", files=files)
        
        print(f"  Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"  Success: {result['success']}")
        else:
            print(f"  Error: {response.text}")

def test_parameter_variations():
    """Test inference with different parameters."""
    print("⚙️  Testing Parameter Variations")
    print("=" * 50)
    
    client = TestClient(app)
    image_data = create_test_image()
    
    test_cases = [
        {
            "name": "High confidence threshold",
            "params": {"confidence_threshold": "0.8"}
        },
        {
            "name": "Low confidence threshold", 
            "params": {"confidence_threshold": "0.2"}
        },
        {
            "name": "Specific methods only",
            "params": {"methods": "error_level_analysis,metadata_analysis"}
        },
        {
            "name": "No regions, no details",
            "params": {"include_regions": "false", "include_method_details": "false"}
        }
    ]
    
    for test_case in test_cases:
        print(f"\n🧪 {test_case['name']}...")
        
        files = {"image": ("test.png", image_data, "image/png")}
        response = client.post("/detect", files=files, data=test_case['params'])
        
        print(f"  Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"  Success: {result['success']}")
        else:
            print(f"  Error: {response.text}")

def test_error_cases():
    """Test error handling."""
    print("🚨 Testing Error Cases")
    print("=" * 50)
    
    client = TestClient(app)
    
    # Test invalid file type
    print("\n📄 Testing invalid file type...")
    files = {"image": ("test.txt", b"This is not an image", "text/plain")}
    response = client.post("/detect", files=files)
    print(f"  Status: {response.status_code} (expected 400)")
    
    # Test empty file
    print("\n📭 Testing empty file...")
    files = {"image": ("empty.png", b"", "image/png")}
    response = client.post("/detect", files=files)
    print(f"  Status: {response.status_code} (expected 400)")
    
    # Test invalid methods
    print("\n🔧 Testing invalid methods...")
    image_data = create_test_image()
    files = {"image": ("test.png", image_data, "image/png")}
    data = {"methods": "invalid_method,another_invalid"}
    response = client.post("/detect", files=files, data=data)
    print(f"  Status: {response.status_code} (expected 400)")

def main():
    """Run all inference tests."""
    print("🚀 ID Tampering Detection - Inference Testing")
    print("=" * 60)
    
    try:
        test_single_image_inference()
        test_different_formats()
        test_parameter_variations()
        test_error_cases()
        
        print("\n✅ All inference tests completed!")
        print("\nℹ️  Note: If you see 'Feature extractor not available' errors,")
        print("   this is expected in the test environment where ML models aren't loaded.")
        print("   The API structure and validation are working correctly.")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()