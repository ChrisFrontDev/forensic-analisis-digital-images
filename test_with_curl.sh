#!/bin/bash

# Test script for ID tampering detection API using cURL

echo "🚀 Testing ID Tampering Detection API with cURL"
echo "================================================"

# Check if server is running
echo "📡 Checking if server is running..."
if curl -s http://localhost:8000/ > /dev/null; then
    echo "✅ Server is running"
else
    echo "❌ Server is not running. Please start it first with:"
    echo "   python run_server.py"
    exit 1
fi

# Create a test image using Python
echo "🖼️  Creating test image..."
python3 -c "
from PIL import Image
import io

# Create a simple test image
img = Image.new('RGB', (200, 200), color='red')
img.save('test_image.png', 'PNG')
print('Test image created: test_image.png')
"

# Test 1: Basic detection
echo ""
echo "🔍 Test 1: Basic image detection"
echo "--------------------------------"
curl -X POST "http://localhost:8000/detect" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@test_image.png" \
  | python3 -m json.tool

# Test 2: Detection with specific methods
echo ""
echo "🔬 Test 2: Detection with specific methods"
echo "------------------------------------------"
curl -X POST "http://localhost:8000/detect" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@test_image.png" \
  -F "methods=error_level_analysis,statistical_analysis" \
  -F "confidence_threshold=0.7" \
  | python3 -m json.tool

# Test 3: Detection with all options
echo ""
echo "⚙️  Test 3: Detection with all options"
echo "-------------------------------------"
curl -X POST "http://localhost:8000/detect" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "image=@test_image.png" \
  -F "methods=error_level_analysis,metadata_analysis,statistical_analysis" \
  -F "confidence_threshold=0.5" \
  -F "include_regions=true" \
  -F "include_method_details=true" \
  | python3 -m json.tool

# Test 4: Health check
echo ""
echo "🏥 Test 4: Health check"
echo "----------------------"
curl -X GET "http://localhost:8000/health" \
  -H "accept: application/json" \
  | python3 -m json.tool

# Test 5: API documentation
echo ""
echo "📚 Test 5: API Documentation"
echo "----------------------------"
echo "API documentation is available at: http://localhost:8000/docs"
echo "You can also test the API interactively there."

# Clean up
echo ""
echo "🧹 Cleaning up..."
rm -f test_image.png

echo ""
echo "✅ cURL tests completed!"
echo ""
echo "💡 Tips:"
echo "   - Start the server with: python run_server.py"
echo "   - View API docs at: http://localhost:8000/docs"
echo "   - Check health at: http://localhost:8000/health"