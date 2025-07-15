"""Unit tests for image loading utilities."""

import pytest
import numpy as np
from io import BytesIO
from PIL import Image
from pathlib import Path

from src.utils.image_loader import ImageLoader
from src.models import ValidationError, ImageFormat


class TestImageLoader:
    """Test cases for ImageLoader class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.loader = ImageLoader()
        
        # Create test images
        self.test_rgb_image = self._create_test_image((100, 100), 'RGB')
        self.test_grayscale_image = self._create_test_image((50, 50), 'L')
        self.test_rgba_image = self._create_test_image((75, 75), 'RGBA')
    
    def _create_test_image(self, size: tuple, mode: str) -> bytes:
        """Create a test image in memory."""
        image = Image.new(mode, size, color='red' if mode != 'L' else 128)
        buffer = BytesIO()
        format_name = 'JPEG' if mode != 'RGBA' else 'PNG'
        # Use higher quality/larger size to ensure file is big enough
        if format_name == 'JPEG':
            image.save(buffer, format=format_name, quality=95)
        else:
            image.save(buffer, format=format_name, optimize=False)
        return buffer.getvalue()
    
    def test_load_from_bytes_valid_jpeg(self):
        """Test loading valid JPEG image from bytes."""
        image_data = self.loader.load_from_bytes(
            self.test_rgb_image, 
            "test.jpg", 
            validate=True
        )
        
        assert image_data is not None
        assert image_data.metadata.filename == "test.jpg"
        assert image_data.metadata.format == ImageFormat.JPEG
        assert image_data.metadata.width == 100
        assert image_data.metadata.height == 100
        assert image_data.metadata.channels == 3
        assert image_data.image_array is not None
        assert image_data.image_hash is not None
        assert len(image_data.image_hash) == 64  # SHA-256 hash length
    
    def test_load_from_bytes_valid_png(self):
        """Test loading valid PNG image from bytes."""
        image_data = self.loader.load_from_bytes(
            self.test_rgba_image, 
            "test.png", 
            validate=True
        )
        
        assert image_data is not None
        assert image_data.metadata.format == ImageFormat.PNG
        assert image_data.metadata.channels == 4  # RGBA
    
    def test_load_from_bytes_grayscale(self):
        """Test loading grayscale image."""
        image_data = self.loader.load_from_bytes(
            self.test_grayscale_image, 
            "test_gray.jpg", 
            validate=True
        )
        
        assert image_data is not None
        assert image_data.metadata.channels == 1
        assert len(image_data.image_array.shape) == 3  # Should be expanded to 3D
        assert image_data.image_array.shape[2] == 1
    
    def test_load_from_bytes_invalid_content(self):
        """Test loading invalid image content."""
        # Create invalid content that's large enough to pass size validation
        invalid_bytes = b"This is not an image content " * 10  # Make it larger
        
        with pytest.raises(ValidationError) as exc_info:
            self.loader.load_from_bytes(invalid_bytes, "test.jpg", validate=True)
        
        assert "invalid_image_content" in str(exc_info.value.error_code)
    
    def test_load_from_bytes_empty_content(self):
        """Test loading empty content."""
        with pytest.raises(ValidationError) as exc_info:
            self.loader.load_from_bytes(b"", "test.jpg", validate=True)
        
        assert "file_too_small" in str(exc_info.value.error_code)
    
    def test_load_from_bytes_oversized_content(self):
        """Test loading oversized content."""
        # Create a large dummy content (simulate oversized file)
        large_content = b"x" * (51 * 1024 * 1024)  # 51MB
        
        with pytest.raises(ValidationError) as exc_info:
            self.loader.load_from_bytes(large_content, "test.jpg", validate=True)
        
        assert "file_too_large" in str(exc_info.value.error_code)
    
    def test_load_from_bytes_unsupported_extension(self):
        """Test loading file with unsupported extension."""
        with pytest.raises(ValidationError) as exc_info:
            self.loader.load_from_bytes(self.test_rgb_image, "test.bmp", validate=True)
        
        assert "unsupported_extension" in str(exc_info.value.error_code)
    
    def test_normalize_image_uint8(self):
        """Test image normalization from uint8."""
        # Create test array
        test_array = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
        
        normalized = self.loader.normalize_image(test_array)
        
        assert normalized.dtype == np.float32
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)
        assert normalized.shape == test_array.shape
    
    def test_normalize_image_with_resize(self):
        """Test image normalization with resizing."""
        test_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        target_size = (50, 50)
        
        normalized = self.loader.normalize_image(test_array, target_size=target_size)
        
        assert normalized.shape[:2] == target_size
        assert normalized.dtype == np.float32
    
    def test_normalize_image_uint16(self):
        """Test image normalization from uint16."""
        test_array = np.random.randint(0, 65536, (50, 50, 3), dtype=np.uint16)
        
        normalized = self.loader.normalize_image(test_array)
        
        assert normalized.dtype == np.float32
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)
    
    def test_normalize_image_float32(self):
        """Test image normalization from float32."""
        test_array = np.random.rand(50, 50, 3).astype(np.float32)
        
        normalized = self.loader.normalize_image(test_array)
        
        assert normalized.dtype == np.float32
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)
    
    def test_convert_format_to_jpeg(self):
        """Test converting image array to JPEG format."""
        test_array = np.random.randint(0, 256, (50, 50, 3), dtype=np.uint8)
        
        jpeg_bytes = self.loader.convert_format(test_array, ImageFormat.JPEG, quality=90)
        
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
        
        # Verify it's a valid JPEG
        assert jpeg_bytes.startswith(b'\xff\xd8\xff')
    
    def test_convert_format_to_png(self):
        """Test converting image array to PNG format."""
        test_array = np.random.randint(0, 256, (50, 50, 4), dtype=np.uint8)  # RGBA
        
        png_bytes = self.loader.convert_format(test_array, ImageFormat.PNG)
        
        assert isinstance(png_bytes, bytes)
        assert len(png_bytes) > 0
        
        # Verify it's a valid PNG
        assert png_bytes.startswith(b'\x89PNG\r\n\x1a\n')
    
    def test_convert_format_float_array(self):
        """Test converting float array to image format."""
        test_array = np.random.rand(50, 50, 3).astype(np.float32)
        
        jpeg_bytes = self.loader.convert_format(test_array, ImageFormat.JPEG)
        
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
    
    def test_convert_format_grayscale(self):
        """Test converting grayscale array to image format."""
        test_array = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        
        jpeg_bytes = self.loader.convert_format(test_array, ImageFormat.JPEG)
        
        assert isinstance(jpeg_bytes, bytes)
        assert len(jpeg_bytes) > 0
    
    def test_convert_format_unsupported_channels(self):
        """Test converting array with unsupported number of channels."""
        test_array = np.random.randint(0, 256, (50, 50, 5), dtype=np.uint8)  # 5 channels
        
        with pytest.raises(ValidationError) as exc_info:
            self.loader.convert_format(test_array, ImageFormat.JPEG)
        
        assert "unsupported_channels" in str(exc_info.value.error_code)
    
    def test_load_without_validation(self):
        """Test loading image without validation."""
        image_data = self.loader.load_from_bytes(
            self.test_rgb_image, 
            "test.jpg", 
            validate=False
        )
        
        assert image_data is not None
        assert image_data.metadata.filename == "test.jpg"
    
    def test_metadata_extraction(self):
        """Test metadata extraction from image."""
        image_data = self.loader.load_from_bytes(
            self.test_rgb_image, 
            "test.jpg", 
            validate=True
        )
        
        metadata = image_data.metadata
        assert metadata.filename == "test.jpg"
        assert metadata.file_size > 0
        assert metadata.width > 0
        assert metadata.height > 0
        assert metadata.channels in [1, 3, 4]
        assert metadata.bit_depth > 0
    
    def test_edge_case_tiny_image(self):
        """Test handling of very small images."""
        # Create a tiny 5x5 image (smaller than MIN_DIMENSION=10)
        tiny_image = Image.new('RGB', (5, 5), color='red')
        buffer = BytesIO()
        tiny_image.save(buffer, format='JPEG', quality=95)
        tiny_bytes = buffer.getvalue()
        
        with pytest.raises(ValidationError) as exc_info:
            self.loader.load_from_bytes(tiny_bytes, "tiny.jpg", validate=True)
        
        # This should trigger image_too_small during content validation
        assert "image_too_small" in str(exc_info.value.error_code)
    
    def test_edge_case_corrupted_image(self):
        """Test handling of corrupted image data."""
        # Create partially corrupted JPEG data
        corrupted_bytes = self.test_rgb_image[:len(self.test_rgb_image)//2]
        
        with pytest.raises(ValidationError):
            self.loader.load_from_bytes(corrupted_bytes, "corrupted.jpg", validate=True)