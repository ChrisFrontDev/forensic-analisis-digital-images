"""Error Level Analysis (ELA) detector for image tampering detection."""

import logging
import time
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image

from ...models import DetectionScore, DetectionMethod, ValidationError
# Import settings with fallback for testing
try:
    from ...config.settings import settings
except ImportError:
    # Fallback settings for testing
    class MockSettings:
        class forensics:
            ela_quality = 90
            ela_scale = 10
    settings = MockSettings()

logger = logging.getLogger(__name__)


class ErrorLevelAnalyzer:
    """Error Level Analysis detector for JPEG tampering detection."""
    
    def __init__(
        self,
        quality: int = None,
        scale: int = None,
        threshold: float = 0.1
    ):
        """
        Initialize ELA analyzer.
        
        Args:
            quality: JPEG quality for recompression (default from settings)
            scale: Scale factor for ELA visualization (default from settings)
            threshold: Threshold for anomaly detection
        """
        # Set defaults and validate parameters
        self.quality = quality if quality is not None else settings.forensics.ela_quality
        self.scale = scale if scale is not None else settings.forensics.ela_scale
        self.threshold = threshold
        
        # Validate parameters
        if not 1 <= self.quality <= 100:
            raise ValueError(f"JPEG quality must be between 1-100, got {self.quality}")
        if not 1 <= self.scale <= 50:
            raise ValueError(f"Scale factor must be between 1-50, got {self.scale}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0-1.0, got {self.threshold}")
    
    def analyze(
        self,
        image_array: np.ndarray,
        image_format: str = "JPEG"
    ) -> DetectionScore:
        """
        Perform Error Level Analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            image_format: Original image format
            
        Returns:
            DetectionScore with ELA analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # ELA only works on JPEG images
            if image_format.upper() not in ["JPEG", "JPG"]:
                logger.warning(f"ELA is most effective on JPEG images, got {image_format}")
            
            # Generate ELA image
            ela_image = self._generate_ela_image(image_array)
            
            # Calculate anomaly score
            anomaly_score = self._calculate_anomaly_score(ela_image)
            
            # Detect suspicious regions
            suspicious_regions = self._detect_suspicious_regions(ela_image)
            
            # Calculate confidence based on anomaly score
            # Ensure values are properly bounded and handle floating point precision
            confidence = max(0.0, min(anomaly_score * 2.0, 1.0))  # Scale to 0-1 range
            tampering_probability = max(0.0, min(anomaly_score, 1.0))
            
            processing_time = max(0.0, time.time() - start_time)  # Ensure non-negative
            
            return DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=suspicious_regions,
                processing_time=processing_time,
                additional_info={
                    "ela_quality": self.quality,
                    "ela_scale": self.scale,
                    "anomaly_score": anomaly_score,
                    "num_suspicious_regions": len(suspicious_regions) if suspicious_regions else 0,
                    "mean_ela_intensity": float(np.mean(ela_image)),
                    "max_ela_intensity": float(np.max(ela_image)),
                    "ela_std": float(np.std(ela_image))
                }
            )
            
        except Exception as e:
            logger.error(f"ELA analysis failed: {str(e)}")
            processing_time = max(0.0, time.time() - start_time)  # Ensure non-negative
            
            return DetectionScore(
                method=DetectionMethod.ERROR_LEVEL_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    "error": str(e),
                    "status": "failed"
                }
            )
    
    def _generate_ela_image(self, image_array: np.ndarray) -> np.ndarray:
        """
        Generate Error Level Analysis image.
        
        Args:
            image_array: Original image array
            
        Returns:
            ELA image as numpy array
        """
        try:
            # Convert to PIL Image
            if len(image_array.shape) == 3:
                if image_array.shape[2] == 3:
                    pil_image = Image.fromarray(image_array.astype(np.uint8), 'RGB')
                elif image_array.shape[2] == 4:
                    # Convert RGBA to RGB for JPEG compression
                    rgb_array = image_array[:, :, :3]
                    pil_image = Image.fromarray(rgb_array.astype(np.uint8), 'RGB')
                else:
                    raise ValidationError(f"Unsupported number of channels: {image_array.shape[2]}")
            else:
                # Grayscale
                pil_image = Image.fromarray(image_array.astype(np.uint8), 'L')
                # Convert to RGB for consistent processing
                pil_image = pil_image.convert('RGB')
            
            # Save original image to memory buffer
            original_buffer = BytesIO()
            pil_image.save(original_buffer, format='JPEG', quality=100)
            original_buffer.seek(0)
            
            # Recompress with specified quality
            compressed_buffer = BytesIO()
            pil_image.save(compressed_buffer, format='JPEG', quality=self.quality)
            compressed_buffer.seek(0)
            
            # Load both images
            original_reloaded = Image.open(original_buffer)
            compressed_reloaded = Image.open(compressed_buffer)
            
            # Convert to numpy arrays
            original_array = np.array(original_reloaded)
            compressed_array = np.array(compressed_reloaded)
            
            # Calculate absolute difference
            ela_array = np.abs(original_array.astype(np.float32) - compressed_array.astype(np.float32))
            
            # Scale the difference for visualization
            ela_array = ela_array * self.scale
            
            # Clip to valid range
            ela_array = np.clip(ela_array, 0, 255)
            
            return ela_array.astype(np.uint8)
            
        except Exception as e:
            logger.error(f"Failed to generate ELA image: {str(e)}")
            raise ValidationError(f"ELA generation failed: {str(e)}", "ela_generation_failed")
    
    def _calculate_anomaly_score(self, ela_image: np.ndarray) -> float:
        """
        Calculate anomaly score from ELA image.
        
        Args:
            ela_image: ELA image array
            
        Returns:
            Anomaly score between 0.0 and 1.0
        """
        try:
            # Convert to grayscale if needed
            if len(ela_image.shape) == 3:
                ela_gray = cv2.cvtColor(ela_image, cv2.COLOR_RGB2GRAY)
            else:
                ela_gray = ela_image
            
            # Calculate various statistical measures
            mean_intensity = np.mean(ela_gray)
            std_intensity = np.std(ela_gray)
            max_intensity = np.max(ela_gray)
            
            # Calculate histogram
            hist, _ = np.histogram(ela_gray, bins=256, range=(0, 256))
            hist_normalized = hist / np.sum(hist)
            
            # Calculate entropy (measure of randomness)
            entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
            
            # High-intensity pixel ratio
            high_intensity_ratio = np.sum(ela_gray > 128) / ela_gray.size
            
            # Edge detection on ELA image
            edges = cv2.Canny(ela_gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Combine metrics into anomaly score
            # Higher values indicate more likely tampering
            intensity_score = min(mean_intensity / 50.0, 1.0)  # Normalize to 0-1
            variance_score = min(std_intensity / 30.0, 1.0)
            entropy_score = min(entropy / 8.0, 1.0)  # Max entropy ~8 for 8-bit
            edge_score = min(edge_density * 10.0, 1.0)
            
            # Weighted combination
            anomaly_score = (
                0.3 * intensity_score +
                0.3 * variance_score +
                0.2 * entropy_score +
                0.2 * edge_score
            )
            
            return min(anomaly_score, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate anomaly score: {str(e)}")
            return 0.0
    
    def _detect_suspicious_regions(
        self,
        ela_image: np.ndarray,
        min_region_size: int = 100
    ) -> Optional[List[Dict[str, int]]]:
        """
        Detect suspicious regions in ELA image.
        
        Args:
            ela_image: ELA image array
            min_region_size: Minimum size for suspicious regions
            
        Returns:
            List of bounding boxes for suspicious regions
        """
        try:
            # Convert to grayscale if needed
            if len(ela_image.shape) == 3:
                ela_gray = cv2.cvtColor(ela_image, cv2.COLOR_RGB2GRAY)
            else:
                ela_gray = ela_image
            
            # Threshold to find high-intensity regions
            threshold_value = np.mean(ela_gray) + 2 * np.std(ela_gray)
            threshold_value = min(threshold_value, 200)  # Cap at reasonable value
            
            _, binary_mask = cv2.threshold(
                ela_gray, 
                threshold_value, 
                255, 
                cv2.THRESH_BINARY
            )
            
            # Find contours
            contours, _ = cv2.findContours(
                binary_mask, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            suspicious_regions = []
            
            for contour in contours:
                # Filter by area
                area = cv2.contourArea(contour)
                if area < min_region_size:
                    continue
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate region statistics
                region_mask = np.zeros_like(ela_gray)
                cv2.fillPoly(region_mask, [contour], 255)
                region_pixels = ela_gray[region_mask > 0]
                
                if len(region_pixels) > 0:
                    region_mean = np.mean(region_pixels)
                    region_std = np.std(region_pixels)
                    
                    # Only include regions with high intensity variation
                    if region_mean > threshold_value * 0.8:
                        suspicious_regions.append({
                            "x": int(x),
                            "y": int(y),
                            "width": int(w),
                            "height": int(h),
                            "area": int(area),
                            "mean_intensity": float(region_mean),
                            "std_intensity": float(region_std)
                        })
            
            # Sort by area (largest first)
            suspicious_regions.sort(key=lambda r: r["area"], reverse=True)
            
            # Limit to top 10 regions
            return suspicious_regions[:10] if suspicious_regions else None
            
        except Exception as e:
            logger.error(f"Failed to detect suspicious regions: {str(e)}")
            return None
    
    def get_ela_visualization(self, image_array: np.ndarray) -> Optional[np.ndarray]:
        """
        Get ELA image for visualization purposes.
        
        Args:
            image_array: Original image array
            
        Returns:
            ELA image for visualization or None if failed
        """
        try:
            return self._generate_ela_image(image_array)
        except Exception as e:
            logger.error(f"Failed to generate ELA visualization: {str(e)}")
            return None