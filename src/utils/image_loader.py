"""Image loading and processing utilities."""

import hashlib
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional, Dict, Any, Union, Tuple

import cv2
import numpy as np
from PIL import Image, ExifTags
from PIL.ExifTags import TAGS

from ..models import (
    ImageData,
    ImageMetadata,
    ImageFormat,
    ValidationError,
    ImageValidator,
)

logger = logging.getLogger(__name__)


class ImageLoader:
    """Handles loading, validation, and preprocessing of images."""
    
    def __init__(self):
        self.validator = ImageValidator()
    
    def load_from_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        validate: bool = True
    ) -> ImageData:
        """Load image from bytes data."""
        
        if validate:
            # Validate file upload
            content_type = self._detect_content_type(image_bytes, filename)
            file_info = self.validator.validate_file_upload(
                image_bytes, filename, content_type
            )
        
        try:
            # Load image with PIL for metadata extraction
            pil_image = Image.open(BytesIO(image_bytes))
            
            # Extract metadata
            metadata = self._extract_metadata(pil_image, filename, len(image_bytes))
            
            # Convert to numpy array for processing
            image_array = self._pil_to_numpy(pil_image)
            
            if validate:
                self.validator.validate_image_array(image_array)
            
            # Compute image hash
            image_hash = self.validator.compute_image_hash(image_bytes)
            
            return ImageData(
                metadata=metadata,
                image_array=image_array,
                image_hash=image_hash,
                processing_timestamp=datetime.utcnow()
            )
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to load image from bytes: {str(e)}")
            raise ValidationError(f"Failed to load image: {str(e)}", "image_load_failed")
    
    def load_from_file(self, file_path: Union[str, Path], validate: bool = True) -> ImageData:
        """Load image from file path."""
        
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise ValidationError(f"File not found: {file_path}", "file_not_found")
        
        try:
            with open(file_path, 'rb') as f:
                image_bytes = f.read()
            
            return self.load_from_bytes(image_bytes, file_path.name, validate)
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to load image from file {file_path}: {str(e)}")
            raise ValidationError(f"Failed to load image file: {str(e)}", "file_load_failed")
    
    def normalize_image(
        self,
        image_array: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        normalize_values: bool = True
    ) -> np.ndarray:
        """Normalize image for processing."""
        
        try:
            # Convert to float32 if needed
            if image_array.dtype != np.float32:
                if image_array.dtype == np.uint8:
                    normalized = image_array.astype(np.float32) / 255.0
                elif image_array.dtype == np.uint16:
                    normalized = image_array.astype(np.float32) / 65535.0
                else:
                    normalized = image_array.astype(np.float32)
            else:
                normalized = image_array.copy()
            
            # Resize if target size specified
            if target_size is not None:
                if len(normalized.shape) == 3:
                    normalized = cv2.resize(normalized, target_size, interpolation=cv2.INTER_LANCZOS4)
                else:
                    normalized = cv2.resize(normalized, target_size, interpolation=cv2.INTER_LANCZOS4)
            
            # Ensure values are in [0, 1] range
            if normalize_values:
                normalized = np.clip(normalized, 0.0, 1.0)
            
            return normalized
            
        except Exception as e:
            logger.error(f"Failed to normalize image: {str(e)}")
            raise ValidationError(f"Image normalization failed: {str(e)}", "normalization_failed")
    
    def convert_format(
        self,
        image_array: np.ndarray,
        target_format: ImageFormat,
        quality: int = 95
    ) -> bytes:
        """Convert image array to specified format."""
        
        try:
            # Convert numpy array back to PIL Image
            if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                # Convert from [0, 1] to [0, 255]
                image_array = (image_array * 255).astype(np.uint8)
            
            if len(image_array.shape) == 3:
                if image_array.shape[2] == 3:
                    pil_image = Image.fromarray(image_array, 'RGB')
                elif image_array.shape[2] == 4:
                    pil_image = Image.fromarray(image_array, 'RGBA')
                else:
                    raise ValidationError(f"Unsupported number of channels: {image_array.shape[2]}", "unsupported_channels")
            else:
                pil_image = Image.fromarray(image_array, 'L')
            
            # Convert to bytes
            output_buffer = BytesIO()
            
            if target_format in [ImageFormat.JPEG, ImageFormat.JPG]:
                # Convert RGBA to RGB for JPEG
                if pil_image.mode == 'RGBA':
                    pil_image = pil_image.convert('RGB')
                pil_image.save(output_buffer, format='JPEG', quality=quality, optimize=True)
            elif target_format == ImageFormat.PNG:
                pil_image.save(output_buffer, format='PNG', optimize=True)
            else:
                raise ValidationError(f"Unsupported target format: {target_format}", "unsupported_format")
            
            return output_buffer.getvalue()
            
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"Failed to convert image format: {str(e)}")
            raise ValidationError(f"Format conversion failed: {str(e)}", "format_conversion_failed")
    
    def _extract_metadata(self, pil_image: Image.Image, filename: str, file_size: int) -> ImageMetadata:
        """Extract metadata from PIL image."""
        
        try:
            # Basic image properties
            width, height = pil_image.size
            format_str = pil_image.format.lower() if pil_image.format else 'unknown'
            
            # Map PIL format to our enum
            if format_str in ['jpeg', 'jpg']:
                image_format = ImageFormat.JPEG
            elif format_str == 'png':
                image_format = ImageFormat.PNG
            else:
                # Default to JPEG for unknown formats
                image_format = ImageFormat.JPEG
            
            # Number of channels
            if pil_image.mode == 'L':
                channels = 1
            elif pil_image.mode == 'RGB':
                channels = 3
            elif pil_image.mode == 'RGBA':
                channels = 4
            else:
                channels = 3  # Default
            
            # Extract EXIF data
            exif_data = self._extract_exif_data(pil_image)
            
            return ImageMetadata(
                filename=filename,
                file_size=file_size,
                format=image_format,
                width=width,
                height=height,
                channels=channels,
                bit_depth=8,  # Most images are 8-bit
                **exif_data
            )
            
        except Exception as e:
            logger.warning(f"Failed to extract complete metadata: {str(e)}")
            # Return minimal metadata
            return ImageMetadata(
                filename=filename,
                file_size=file_size,
                format=ImageFormat.JPEG,
                width=pil_image.size[0] if pil_image.size else 0,
                height=pil_image.size[1] if pil_image.size else 0,
                channels=3
            )
    
    def _extract_exif_data(self, pil_image: Image.Image) -> Dict[str, Any]:
        """Extract EXIF data from PIL image."""
        
        exif_data = {}
        
        try:
            exif = pil_image._getexif()
            if exif is not None:
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    
                    # Extract specific metadata fields
                    if tag == 'Make':
                        exif_data['camera_make'] = str(value)
                    elif tag == 'Model':
                        exif_data['camera_model'] = str(value)
                    elif tag == 'DateTime':
                        try:
                            exif_data['creation_date'] = datetime.strptime(str(value), '%Y:%m:%d %H:%M:%S')
                        except:
                            pass
                    elif tag == 'Software':
                        exif_data['software'] = str(value)
                    elif tag == 'ColorSpace':
                        exif_data['color_space'] = str(value)
                    elif tag == 'XResolution' or tag == 'YResolution':
                        if 'dpi' not in exif_data:
                            exif_data['dpi'] = (0, 0)
                        if tag == 'XResolution':
                            exif_data['dpi'] = (int(float(value)), exif_data['dpi'][1])
                        else:
                            exif_data['dpi'] = (exif_data['dpi'][0], int(float(value)))
                    
                    # Extract GPS data if present
                    elif tag == 'GPSInfo':
                        gps_data = self._extract_gps_data(value)
                        if gps_data:
                            exif_data['gps_coordinates'] = gps_data
                            
        except Exception as e:
            logger.debug(f"Failed to extract EXIF data: {str(e)}")
        
        return exif_data
    
    def _extract_gps_data(self, gps_info: Dict) -> Optional[Dict[str, float]]:
        """Extract GPS coordinates from EXIF GPS info."""
        
        try:
            if not gps_info:
                return None
            
            def convert_to_degrees(value):
                """Convert GPS coordinate to degrees."""
                d, m, s = value
                return d + (m / 60.0) + (s / 3600.0)
            
            gps_data = {}
            
            if 'GPSLatitude' in gps_info and 'GPSLatitudeRef' in gps_info:
                lat = convert_to_degrees(gps_info['GPSLatitude'])
                if gps_info['GPSLatitudeRef'] == 'S':
                    lat = -lat
                gps_data['latitude'] = lat
            
            if 'GPSLongitude' in gps_info and 'GPSLongitudeRef' in gps_info:
                lon = convert_to_degrees(gps_info['GPSLongitude'])
                if gps_info['GPSLongitudeRef'] == 'W':
                    lon = -lon
                gps_data['longitude'] = lon
            
            return gps_data if gps_data else None
            
        except Exception as e:
            logger.debug(f"Failed to extract GPS data: {str(e)}")
            return None
    
    def _detect_content_type(self, image_bytes: bytes, filename: str) -> str:
        """Detect content type from image bytes and filename."""
        
        # Check magic bytes
        if image_bytes.startswith(b'\xff\xd8\xff'):
            return 'image/jpeg'
        elif image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
            return 'image/png'
        
        # Fallback to file extension
        ext = Path(filename).suffix.lower()
        if ext in ['.jpg', '.jpeg']:
            return 'image/jpeg'
        elif ext == '.png':
            return 'image/png'
        
        # Default
        return 'image/jpeg'
    
    def _pil_to_numpy(self, pil_image: Image.Image) -> np.ndarray:
        """Convert PIL image to numpy array."""
        
        try:
            # Convert to RGB if needed
            if pil_image.mode not in ['L', 'RGB', 'RGBA']:
                if pil_image.mode == 'P':
                    pil_image = pil_image.convert('RGB')
                elif pil_image.mode in ['CMYK', 'YCbCr']:
                    pil_image = pil_image.convert('RGB')
                else:
                    pil_image = pil_image.convert('RGB')
            
            # Convert to numpy array
            image_array = np.array(pil_image)
            
            # Ensure proper shape for grayscale images
            if len(image_array.shape) == 2:
                image_array = np.expand_dims(image_array, axis=2)
            
            return image_array
            
        except Exception as e:
            logger.error(f"Failed to convert PIL image to numpy: {str(e)}")
            raise ValidationError(f"PIL to numpy conversion failed: {str(e)}", "conversion_failed")