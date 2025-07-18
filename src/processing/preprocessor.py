"""Image preprocessing pipeline for tampering detection."""

import logging
from typing import Optional, Tuple, Union, Dict, Any
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from ..models.image import ImageData, ImageMetadata, ImageFormat
from ..models.validation import ValidationError, ImageValidator
from ..utils.image_loader import ImageLoader

logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    """Custom preprocessing error."""
    
    def __init__(self, message: str, error_code: str = "preprocessing_error"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class PreProcessor:
    """Image preprocessing pipeline for tampering detection."""
    
    def __init__(
        self,
        target_size: Optional[Tuple[int, int]] = None,
        quality_threshold: float = 0.3,
        enable_enhancement: bool = True,
        max_file_size: int = 50 * 1024 * 1024  # 50MB
    ):
        """
        Initialize preprocessor.
        
        Args:
            target_size: Target image size (width, height) for resizing
            quality_threshold: Minimum quality score (0-1) for image acceptance
            enable_enhancement: Whether to apply image enhancement
            max_file_size: Maximum allowed file size in bytes
        """
        self.target_size = target_size
        self.quality_threshold = quality_threshold
        self.enable_enhancement = enable_enhancement
        self.max_file_size = max_file_size
        
        self.image_loader = ImageLoader()
        self.validator = ImageValidator()
    
    def process_from_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        validate: bool = True,
        normalize: bool = True
    ) -> ImageData:
        """
        Process image from bytes data.
        
        Args:
            image_bytes: Raw image bytes
            filename: Original filename
            validate: Whether to perform validation
            normalize: Whether to normalize the image
            
        Returns:
            Processed ImageData object
            
        Raises:
            PreprocessingError: If preprocessing fails
            ValidationError: If validation fails
        """
        try:
            logger.info(f"Processing image from bytes: {filename}")
            
            # Load image data
            image_data = self.image_loader.load_from_bytes(
                image_bytes, filename, validate=validate
            )
            
            # Perform quality checks
            if validate:
                self._perform_quality_checks(image_data)
            
            # Apply preprocessing steps
            if image_data.image_array is not None:
                processed_array = self._preprocess_image_array(
                    image_data.image_array, normalize=normalize
                )
                image_data.image_array = processed_array
            
            logger.info(f"Successfully processed image: {filename}")
            return image_data
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to process image from bytes: {str(e)}")
            raise PreprocessingError(
                f"Image preprocessing failed: {str(e)}",
                "preprocessing_failed"
            )
    
    def process_from_file(
        self,
        file_path: Union[str, Path],
        validate: bool = True,
        normalize: bool = True
    ) -> ImageData:
        """
        Process image from file path.
        
        Args:
            file_path: Path to image file
            validate: Whether to perform validation
            normalize: Whether to normalize the image
            
        Returns:
            Processed ImageData object
            
        Raises:
            PreprocessingError: If preprocessing fails
            ValidationError: If validation fails
        """
        try:
            file_path = Path(file_path)
            logger.info(f"Processing image from file: {file_path}")
            
            # Check file exists and size
            if not file_path.exists():
                raise PreprocessingError(
                    f"File not found: {file_path}",
                    "file_not_found"
                )
            
            file_size = file_path.stat().st_size
            if file_size > self.max_file_size:
                raise PreprocessingError(
                    f"File size {file_size} exceeds maximum: {self.max_file_size}",
                    "file_too_large"
                )
            
            # Load and process
            with open(file_path, 'rb') as f:
                image_bytes = f.read()
            
            return self.process_from_bytes(
                image_bytes, file_path.name, validate=validate, normalize=normalize
            )
            
        except (ValidationError, PreprocessingError):
            raise
        except Exception as e:
            logger.error(f"Failed to process image from file: {str(e)}")
            raise PreprocessingError(
                f"File processing failed: {str(e)}",
                "file_processing_failed"
            )
    
    def resize_image(
        self,
        image_array: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        maintain_aspect_ratio: bool = True
    ) -> np.ndarray:
        """
        Resize image array.
        
        Args:
            image_array: Input image array
            target_size: Target size (width, height)
            maintain_aspect_ratio: Whether to maintain aspect ratio
            
        Returns:
            Resized image array
        """
        try:
            if target_size is None:
                target_size = self.target_size
            
            if target_size is None:
                return image_array
            
            height, width = image_array.shape[:2]
            target_width, target_height = target_size
            
            if maintain_aspect_ratio:
                # Calculate scaling factor to maintain aspect ratio
                scale_x = target_width / width
                scale_y = target_height / height
                scale = min(scale_x, scale_y)
                
                new_width = int(width * scale)
                new_height = int(height * scale)
                
                # Resize image
                resized = cv2.resize(
                    image_array, (new_width, new_height),
                    interpolation=cv2.INTER_LANCZOS4
                )
                
                # Pad to target size if needed
                if new_width != target_width or new_height != target_height:
                    if len(image_array.shape) == 3:
                        padded = np.zeros((target_height, target_width, image_array.shape[2]), dtype=image_array.dtype)
                    else:
                        padded = np.zeros((target_height, target_width), dtype=image_array.dtype)
                    
                    # Center the resized image
                    y_offset = (target_height - new_height) // 2
                    x_offset = (target_width - new_width) // 2
                    
                    if len(image_array.shape) == 3:
                        padded[y_offset:y_offset+new_height, x_offset:x_offset+new_width, :] = resized
                    else:
                        padded[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
                    
                    return padded
                else:
                    return resized
            else:
                # Direct resize without maintaining aspect ratio
                return cv2.resize(
                    image_array, target_size,
                    interpolation=cv2.INTER_LANCZOS4
                )
                
        except Exception as e:
            logger.error(f"Failed to resize image: {str(e)}")
            raise PreprocessingError(
                f"Image resizing failed: {str(e)}",
                "resize_failed"
            )
    
    def normalize_image(
        self,
        image_array: np.ndarray,
        method: str = "standard"
    ) -> np.ndarray:
        """
        Normalize image array.
        
        Args:
            image_array: Input image array
            method: Normalization method ("standard", "minmax", "zscore")
            
        Returns:
            Normalized image array
        """
        try:
            if method == "standard":
                # Convert to float32 and normalize to [0, 1]
                if image_array.dtype == np.uint8:
                    return image_array.astype(np.float32) / 255.0
                elif image_array.dtype == np.uint16:
                    return image_array.astype(np.float32) / 65535.0
                elif image_array.dtype in [np.float32, np.float64]:
                    # Ensure values are in [0, 1] range
                    return np.clip(image_array.astype(np.float32), 0.0, 1.0)
                else:
                    return image_array.astype(np.float32)
            
            elif method == "minmax":
                # Min-max normalization to [0, 1]
                min_val = np.min(image_array)
                max_val = np.max(image_array)
                if max_val > min_val:
                    return ((image_array - min_val) / (max_val - min_val)).astype(np.float32)
                else:
                    return np.zeros_like(image_array, dtype=np.float32)
            
            elif method == "zscore":
                # Z-score normalization
                mean = np.mean(image_array)
                std = np.std(image_array)
                if std > 0:
                    return ((image_array - mean) / std).astype(np.float32)
                else:
                    return (image_array - mean).astype(np.float32)
            
            else:
                raise PreprocessingError(
                    f"Unknown normalization method: {method}",
                    "invalid_normalization_method"
                )
                
        except PreprocessingError:
            raise
        except Exception as e:
            logger.error(f"Failed to normalize image: {str(e)}")
            raise PreprocessingError(
                f"Image normalization failed: {str(e)}",
                "normalization_failed"
            )
    
    def enhance_image(self, image_array: np.ndarray) -> np.ndarray:
        """
        Apply image enhancement techniques.
        
        Args:
            image_array: Input image array
            
        Returns:
            Enhanced image array
        """
        try:
            if not self.enable_enhancement:
                return image_array
            
            # Convert to PIL Image for enhancement
            if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                pil_array = (image_array * 255).astype(np.uint8)
            else:
                pil_array = image_array.astype(np.uint8)
            
            if len(pil_array.shape) == 3:
                if pil_array.shape[2] == 3:
                    pil_image = Image.fromarray(pil_array, 'RGB')
                elif pil_array.shape[2] == 4:
                    pil_image = Image.fromarray(pil_array, 'RGBA')
                else:
                    return image_array  # Skip enhancement for unsupported formats
            else:
                pil_image = Image.fromarray(pil_array, 'L')
            
            # Apply subtle enhancements
            # Slight contrast enhancement
            enhancer = ImageEnhance.Contrast(pil_image)
            enhanced = enhancer.enhance(1.1)
            
            # Slight sharpness enhancement
            enhancer = ImageEnhance.Sharpness(enhanced)
            enhanced = enhancer.enhance(1.05)
            
            # Convert back to numpy array
            enhanced_array = np.array(enhanced)
            
            # Maintain original data type
            if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                return enhanced_array.astype(np.float32) / 255.0
            else:
                return enhanced_array.astype(image_array.dtype)
                
        except Exception as e:
            logger.warning(f"Image enhancement failed, returning original: {str(e)}")
            return image_array
    
    def convert_color_space(
        self,
        image_array: np.ndarray,
        target_space: str = "RGB"
    ) -> np.ndarray:
        """
        Convert image color space.
        
        Args:
            image_array: Input image array
            target_space: Target color space ("RGB", "BGR", "GRAY", "HSV", "LAB")
            
        Returns:
            Converted image array
        """
        try:
            if len(image_array.shape) == 2:
                # Already grayscale
                if target_space == "GRAY":
                    return image_array
                elif target_space in ["RGB", "BGR"]:
                    return cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
                else:
                    raise PreprocessingError(
                        f"Cannot convert grayscale to {target_space}",
                        "invalid_color_conversion"
                    )
            
            # Assume input is RGB (from PIL)
            if target_space == "RGB":
                return image_array
            elif target_space == "BGR":
                return cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            elif target_space == "GRAY":
                return cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            elif target_space == "HSV":
                return cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
            elif target_space == "LAB":
                return cv2.cvtColor(image_array, cv2.COLOR_RGB2LAB)
            else:
                raise PreprocessingError(
                    f"Unsupported color space: {target_space}",
                    "unsupported_color_space"
                )
                
        except PreprocessingError:
            raise
        except Exception as e:
            logger.error(f"Failed to convert color space: {str(e)}")
            raise PreprocessingError(
                f"Color space conversion failed: {str(e)}",
                "color_conversion_failed"
            )
    
    def _preprocess_image_array(
        self,
        image_array: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Apply preprocessing steps to image array.
        
        Args:
            image_array: Input image array
            normalize: Whether to normalize the image
            
        Returns:
            Preprocessed image array
        """
        try:
            processed = image_array.copy()
            
            # Resize if target size specified
            if self.target_size is not None:
                processed = self.resize_image(processed, self.target_size)
            
            # Apply enhancement
            if self.enable_enhancement:
                processed = self.enhance_image(processed)
            
            # Normalize
            if normalize:
                processed = self.normalize_image(processed, method="standard")
            
            return processed
            
        except Exception as e:
            logger.error(f"Failed to preprocess image array: {str(e)}")
            raise PreprocessingError(
                f"Image array preprocessing failed: {str(e)}",
                "array_preprocessing_failed"
            )
    
    def _perform_quality_checks(self, image_data: ImageData) -> None:
        """
        Perform quality checks on image data.
        
        Args:
            image_data: Image data to check
            
        Raises:
            PreprocessingError: If quality checks fail
        """
        try:
            if image_data.image_array is None:
                raise PreprocessingError(
                    "Image array is None",
                    "null_image_array"
                )
            
            # Check for corrupted or invalid images
            if np.all(image_data.image_array == 0):
                raise PreprocessingError(
                    "Image appears to be completely black (all zeros)",
                    "black_image"
                )
            
            # Check image quality using various metrics
            quality_score = self._calculate_quality_score(image_data.image_array)
            
            if quality_score < self.quality_threshold:
                logger.warning(
                    f"Image quality score {quality_score:.3f} below threshold {self.quality_threshold}"
                )
                # Don't raise error, just log warning for now
            
            # Check for extremely low contrast
            if len(image_data.image_array.shape) == 3:
                gray = cv2.cvtColor(image_data.image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_data.image_array
            
            contrast = np.std(gray)
            if contrast < 5.0:  # Very low contrast threshold
                logger.warning(f"Image has very low contrast: {contrast:.2f}")
            
        except PreprocessingError:
            raise
        except Exception as e:
            logger.error(f"Quality check failed: {str(e)}")
            raise PreprocessingError(
                f"Quality check failed: {str(e)}",
                "quality_check_failed"
            )
    
    def _calculate_quality_score(self, image_array: np.ndarray) -> float:
        """
        Calculate image quality score.
        
        Args:
            image_array: Input image array
            
        Returns:
            Quality score between 0 and 1
        """
        try:
            # Convert to grayscale if needed
            if len(image_array.shape) == 3:
                if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                    gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                else:
                    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                    gray = (image_array * 255).astype(np.uint8)
                else:
                    gray = image_array.astype(np.uint8)
            
            # Calculate various quality metrics
            
            # 1. Laplacian variance (sharpness)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(laplacian_var / 1000.0, 1.0)  # Normalize
            
            # 2. Contrast (standard deviation)
            contrast_score = min(np.std(gray) / 64.0, 1.0)  # Normalize
            
            # 3. Brightness distribution (avoid over/under exposure)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist_norm = hist / hist.sum()
            
            # Penalize images with too many pixels at extremes
            extreme_pixels = hist_norm[0] + hist_norm[255]
            brightness_score = max(0.0, 1.0 - extreme_pixels * 2)
            
            # 4. Noise estimation (using high-frequency content)
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            noise_response = cv2.filter2D(gray, cv2.CV_64F, kernel)
            noise_level = np.std(noise_response)
            noise_score = max(0.0, 1.0 - noise_level / 100.0)  # Lower noise is better
            
            # Combine scores with weights
            quality_score = (
                0.3 * sharpness_score +
                0.3 * contrast_score +
                0.2 * brightness_score +
                0.2 * noise_score
            )
            
            return max(0.0, min(1.0, quality_score))
            
        except Exception as e:
            logger.warning(f"Failed to calculate quality score: {str(e)}")
            return 0.5  # Default neutral score