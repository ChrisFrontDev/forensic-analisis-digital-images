"""Tests for image preprocessing pipeline."""

import pytest
import numpy as np
from pathlib import Path
from io import BytesIO
from PIL import Image
import tempfile
import os

from src.processing.preprocessor import PreProcessor, PreprocessingError
from src.models.validation import ValidationError
from src.models.image import ImageData, ImageMetadata, ImageFormat


class TestPreProcessor:
    """Test cases for PreProcessor class."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance for testing."""
        return PreProcessor(
            target_size=(512, 512),
            quality_threshold=0.3,
            enable_enhancement=True
        )
    
    @pytest.fixture
    def sample_image_bytes(self):
        """Create sample image bytes for testing."""
        # Create a simple RGB image
        image = Image.new('RGB', (100, 100), color='red')
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=95)
        return buffer.getvalue()
    
    @pytest.fixture
    def sample_png_bytes(self):
        """Create sample PNG image bytes for testing."""
        image = Image.new('RGB', (200, 150), color='blue')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
        return buffer.getvalue()
    
    @pytest.fixture
    def corrupted_image_bytes(self):
        """Create corrupted image bytes for testing."""
        return b'not_an_image_file'
    
    @pytest.fixture
    def black_image_bytes(self):
        """Create completely black image for testing."""
        image = Image.new('RGB', (100, 100), color='black')
        buffer = BytesIO()
        image.save(buffer, format='JPEG')
        return buffer.getvalue()
    
    @pytest.fixture
    def large_image_bytes(self):
        """Create large image for testing size limits."""
        image = Image.new('RGB', (4000, 3000), color='green')
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=95)
        return buffer.getvalue()
    
    @pytest.fixture
    def temp_image_file(self, sample_image_bytes):
        """Create temporary image file for testing."""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            f.write(sample_image_bytes)
            temp_path = f.name
        
        yield temp_path
        
        # Cleanup
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    
    def test_init_default_parameters(self):
        """Test preprocessor initialization with default parameters."""
        preprocessor = PreProcessor()
        
        assert preprocessor.target_size is None
        assert preprocessor.quality_threshold == 0.3
        assert preprocessor.enable_enhancement is True
        assert preprocessor.max_file_size == 50 * 1024 * 1024
    
    def test_init_custom_parameters(self):
        """Test preprocessor initialization with custom parameters."""
        preprocessor = PreProcessor(
            target_size=(256, 256),
            quality_threshold=0.5,
            enable_enhancement=False,
            max_file_size=10 * 1024 * 1024
        )
        
        assert preprocessor.target_size == (256, 256)
        assert preprocessor.quality_threshold == 0.5
        assert preprocessor.enable_enhancement is False
        assert preprocessor.max_file_size == 10 * 1024 * 1024
    
    def test_process_from_bytes_success(self, preprocessor, sample_image_bytes):
        """Test successful processing from bytes."""
        result = preprocessor.process_from_bytes(
            sample_image_bytes, 'test.jpg', validate=True, normalize=True
        )
        
        assert isinstance(result, ImageData)
        assert result.metadata.filename == 'test.jpg'
        assert result.metadata.format == ImageFormat.JPEG
        assert result.image_array is not None
        assert result.image_array.dtype == np.float32
        assert result.image_hash is not None
    
    def test_process_from_bytes_png(self, preprocessor, sample_png_bytes):
        """Test processing PNG image from bytes."""
        result = preprocessor.process_from_bytes(
            sample_png_bytes, 'test.png', validate=True, normalize=True
        )
        
        assert isinstance(result, ImageData)
        assert result.metadata.filename == 'test.png'
        assert result.metadata.format == ImageFormat.PNG
        assert result.image_array is not None
    
    def test_process_from_bytes_no_validation(self, preprocessor, sample_image_bytes):
        """Test processing without validation."""
        result = preprocessor.process_from_bytes(
            sample_image_bytes, 'test.jpg', validate=False, normalize=True
        )
        
        assert isinstance(result, ImageData)
        assert result.image_array is not None
    
    def test_process_from_bytes_no_normalization(self, preprocessor, sample_image_bytes):
        """Test processing without normalization."""
        result = preprocessor.process_from_bytes(
            sample_image_bytes, 'test.jpg', validate=True, normalize=False
        )
        
        assert isinstance(result, ImageData)
        assert result.image_array is not None
        # Should still be uint8 without normalization
        assert result.image_array.dtype == np.uint8
    
    def test_process_from_bytes_corrupted_image(self, preprocessor, corrupted_image_bytes):
        """Test processing corrupted image bytes."""
        with pytest.raises(ValidationError):
            preprocessor.process_from_bytes(
                corrupted_image_bytes, 'corrupted.jpg', validate=True
            )
    
    def test_process_from_file_success(self, preprocessor, temp_image_file):
        """Test successful processing from file."""
        result = preprocessor.process_from_file(
            temp_image_file, validate=True, normalize=True
        )
        
        assert isinstance(result, ImageData)
        assert result.image_array is not None
        assert result.image_array.dtype == np.float32
    
    def test_process_from_file_not_found(self, preprocessor):
        """Test processing non-existent file."""
        with pytest.raises(PreprocessingError) as exc_info:
            preprocessor.process_from_file('nonexistent.jpg')
        
        assert exc_info.value.error_code == "file_not_found"
    
    def test_process_from_file_too_large(self, preprocessor):
        """Test processing file that's too large."""
        # Create preprocessor with small max file size
        small_preprocessor = PreProcessor(max_file_size=100)  # 100 bytes
        
        # Create temporary file larger than limit
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            f.write(b'x' * 200)  # 200 bytes
            temp_path = f.name
        
        try:
            with pytest.raises(PreprocessingError) as exc_info:
                small_preprocessor.process_from_file(temp_path)
            
            assert exc_info.value.error_code == "file_too_large"
        finally:
            os.unlink(temp_path)
    
    def test_resize_image_maintain_aspect_ratio(self, preprocessor):
        """Test image resizing with aspect ratio maintenance."""
        # Create test image (100x50)
        image_array = np.random.randint(0, 255, (50, 100, 3), dtype=np.uint8)
        
        # Resize to 200x200 maintaining aspect ratio
        resized = preprocessor.resize_image(
            image_array, target_size=(200, 200), maintain_aspect_ratio=True
        )
        
        assert resized.shape == (200, 200, 3)
        # Check that the image is centered with padding
        assert np.any(resized == 0)  # Should have padding
    
    def test_resize_image_no_aspect_ratio(self, preprocessor):
        """Test image resizing without aspect ratio maintenance."""
        image_array = np.random.randint(0, 255, (50, 100, 3), dtype=np.uint8)
        
        resized = preprocessor.resize_image(
            image_array, target_size=(200, 150), maintain_aspect_ratio=False
        )
        
        assert resized.shape == (150, 200, 3)
    
    def test_resize_image_no_target_size(self, preprocessor):
        """Test resize with no target size specified."""
        image_array = np.random.randint(0, 255, (50, 100, 3), dtype=np.uint8)
        
        # Create preprocessor without target size
        no_resize_preprocessor = PreProcessor(target_size=None)
        resized = no_resize_preprocessor.resize_image(image_array)
        
        # Should return original image
        np.testing.assert_array_equal(resized, image_array)
    
    def test_normalize_image_standard(self, preprocessor):
        """Test standard normalization."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        normalized = preprocessor.normalize_image(image_array, method="standard")
        
        assert normalized.dtype == np.float32
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)
    
    def test_normalize_image_minmax(self, preprocessor):
        """Test min-max normalization."""
        image_array = np.random.randint(50, 200, (50, 50, 3), dtype=np.uint8)
        
        normalized = preprocessor.normalize_image(image_array, method="minmax")
        
        assert normalized.dtype == np.float32
        assert np.min(normalized) == pytest.approx(0.0, abs=1e-6)
        assert np.max(normalized) == pytest.approx(1.0, abs=1e-6)
    
    def test_normalize_image_zscore(self, preprocessor):
        """Test z-score normalization."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        normalized = preprocessor.normalize_image(image_array, method="zscore")
        
        assert normalized.dtype == np.float32
        assert np.mean(normalized) == pytest.approx(0.0, abs=1e-6)
        assert np.std(normalized) == pytest.approx(1.0, abs=1e-6)
    
    def test_normalize_image_invalid_method(self, preprocessor):
        """Test normalization with invalid method."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        with pytest.raises(PreprocessingError) as exc_info:
            preprocessor.normalize_image(image_array, method="invalid")
        
        assert exc_info.value.error_code == "invalid_normalization_method"
    
    def test_enhance_image_enabled(self, preprocessor):
        """Test image enhancement when enabled."""
        image_array = np.random.randint(100, 150, (50, 50, 3), dtype=np.uint8)
        
        enhanced = preprocessor.enhance_image(image_array)
        
        assert enhanced.shape == image_array.shape
        assert enhanced.dtype == image_array.dtype
        # Enhanced image should be different from original
        assert not np.array_equal(enhanced, image_array)
    
    def test_enhance_image_disabled(self):
        """Test image enhancement when disabled."""
        preprocessor = PreProcessor(enable_enhancement=False)
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        enhanced = preprocessor.enhance_image(image_array)
        
        # Should return original image unchanged
        np.testing.assert_array_equal(enhanced, image_array)
    
    def test_enhance_image_grayscale(self, preprocessor):
        """Test enhancement of grayscale image."""
        image_array = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        
        enhanced = preprocessor.enhance_image(image_array)
        
        assert enhanced.shape == image_array.shape
        assert enhanced.dtype == image_array.dtype
    
    def test_convert_color_space_rgb_to_bgr(self, preprocessor):
        """Test RGB to BGR conversion."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        converted = preprocessor.convert_color_space(image_array, "BGR")
        
        assert converted.shape == image_array.shape
        # BGR should be different from RGB
        assert not np.array_equal(converted, image_array)
    
    def test_convert_color_space_rgb_to_gray(self, preprocessor):
        """Test RGB to grayscale conversion."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        converted = preprocessor.convert_color_space(image_array, "GRAY")
        
        assert converted.shape == (50, 50)
    
    def test_convert_color_space_gray_to_rgb(self, preprocessor):
        """Test grayscale to RGB conversion."""
        image_array = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        
        converted = preprocessor.convert_color_space(image_array, "RGB")
        
        assert converted.shape == (50, 50, 3)
    
    def test_convert_color_space_invalid(self, preprocessor):
        """Test conversion to invalid color space."""
        image_array = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        
        with pytest.raises(PreprocessingError) as exc_info:
            preprocessor.convert_color_space(image_array, "INVALID")
        
        assert exc_info.value.error_code == "unsupported_color_space"
    
    def test_quality_checks_black_image(self, preprocessor, black_image_bytes):
        """Test quality checks with completely black image."""
        with pytest.raises(PreprocessingError) as exc_info:
            preprocessor.process_from_bytes(black_image_bytes, 'black.jpg')
        
        assert exc_info.value.error_code == "black_image"
    
    def test_quality_score_calculation(self, preprocessor):
        """Test quality score calculation."""
        # Create high-quality image (sharp, good contrast)
        high_quality = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        score_high = preprocessor._calculate_quality_score(high_quality)
        
        # Create low-quality image (blurred, low contrast)
        low_quality = np.full((100, 100, 3), 128, dtype=np.uint8)  # Uniform gray
        score_low = preprocessor._calculate_quality_score(low_quality)
        
        assert 0.0 <= score_high <= 1.0
        assert 0.0 <= score_low <= 1.0
        # High quality should have better score than uniform gray
        assert score_high > score_low
    
    def test_preprocessing_error_creation(self):
        """Test PreprocessingError creation."""
        error = PreprocessingError("Test message", "test_code")
        
        assert str(error) == "Test message"
        assert error.message == "Test message"
        assert error.error_code == "test_code"
    
    def test_preprocessing_error_default_code(self):
        """Test PreprocessingError with default error code."""
        error = PreprocessingError("Test message")
        
        assert error.error_code == "preprocessing_error"
    
    def test_process_float_image_array(self, preprocessor):
        """Test processing with float image array."""
        # Create float image array
        image_array = np.random.rand(50, 50, 3).astype(np.float32)
        
        # Create mock image data
        metadata = ImageMetadata(
            filename="test.jpg",
            file_size=1000,
            format=ImageFormat.JPEG,
            width=50,
            height=50,
            channels=3
        )
        
        image_data = ImageData(metadata=metadata, image_array=image_array)
        
        # Test preprocessing steps
        processed = preprocessor._preprocess_image_array(image_array, normalize=True)
        
        assert processed.dtype == np.float32
        assert np.all(processed >= 0.0)
        assert np.all(processed <= 1.0)
    
    def test_resize_grayscale_image(self, preprocessor):
        """Test resizing grayscale image."""
        image_array = np.random.randint(0, 255, (50, 100), dtype=np.uint8)
        
        resized = preprocessor.resize_image(
            image_array, target_size=(200, 200), maintain_aspect_ratio=True
        )
        
        assert resized.shape == (200, 200)
    
    def test_normalize_uniform_image(self, preprocessor):
        """Test normalization of uniform image (all same values)."""
        image_array = np.full((50, 50, 3), 128, dtype=np.uint8)
        
        # Min-max normalization of uniform image should return zeros
        normalized = preprocessor.normalize_image(image_array, method="minmax")
        
        assert np.all(normalized == 0.0)
    
    def test_normalize_zero_std_image(self, preprocessor):
        """Test z-score normalization of image with zero standard deviation."""
        image_array = np.full((50, 50, 3), 128, dtype=np.uint8)
        
        normalized = preprocessor.normalize_image(image_array, method="zscore")
        
        # Should return image minus mean (which should be zero for uniform image)
        assert np.all(normalized == 0.0)


if __name__ == "__main__":
    pytest.main([__file__])