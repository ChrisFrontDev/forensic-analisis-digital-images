#!/usr/bin/env python3
"""Interactive client for testing the ID tampering detection API."""

import requests
import io
import sys
from pathlib import Path
from PIL import Image

def create_test_image(filename="test_image.png", size=(300, 200), color='blue'):
    """Create and save a test image."""
    image = Image.new('RGB', size, color=color)
    image.save(filename, 'PNG')
    return filename

def test_with_requests(server_url="http://localhost:8000"):
    """Test the API using requests library."""
    print(f"🌐 Testing API at: {server_url}")
    
    # Check if server is running
    try:
        response = requests.get(f"{server_url}/")
        print(f"✅ Server is running: {response.json()['message']}")
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running. Please start it first with:")
        print("   python run_server.py")
        return
    
    # Create test image
    test_image_path = create_test_image()
    print(f"🖼️  Created test image: {test_image_path}")
    
    # Test detection
    print("\n🔍 Testing image detection...")
    
    with open(test_image_path, 'rb') as f:
        files = {'image': (test_image_path, f, 'image/png')}
        data = {
            'methods': 'error_level_analysis,statistical_analysis',
            'confidence_threshold': 0.6,
            'include_regions': True,
            'include_method_details': True
        }
        
        response = requests.post(f"{server_url}/detect", files=files, data=data)
    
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
        else:
            print(f"❌ Error: {result['error']}")
    else:
        print(f"❌ Request failed: {response.text}")
    
    # Clean up
    Path(test_image_path).unlink()
    print(f"🧹 Cleaned up: {test_image_path}")

def test_health_endpoint(server_url="http://localhost:8000"):
    """Test the health endpoint."""
    print(f"\n🏥 Testing health endpoint...")
    
    try:
        response = requests.get(f"{server_url}/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ Health Status: {health_data['status']}")
            print(f"📊 Models Loaded: {health_data.get('models_loaded', {})}")
            print(f"⏱️  Uptime: {health_data.get('uptime', 0):.2f}s")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")

def main():
    """Main function to run all tests."""
    print("🚀 ID Tampering Detection - Interactive Client Test")
    print("=" * 55)
    
    # Check if requests is available
    try:
        import requests
    except ImportError:
        print("❌ 'requests' library not found. Install it with:")
        print("   pip install requests")
        return
    
    server_url = "http://localhost:8000"
    
    test_with_requests(server_url)
    test_health_endpoint(server_url)
    
    print(f"\n💡 You can also:")
    print(f"   - View API docs at: {server_url}/docs")
    print(f"   - Test interactively at: {server_url}/docs")
    print(f"   - Check monitoring at: {server_url}/monitoring/stats")

if __name__ == "__main__":
    main()