"""JPEG ghost detection for double compression analysis."""

import logging
import time
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image
from scipy import fft
from scipy.signal import find_peaks

from ...models import DetectionScore, DetectionMethod, ValidationError

logger = logging.getLogger(__name__)


class JPEGGhostDetector:
    """JPEG ghost detector for double compression analysis."""
    
    def __init__(
        self,
        quality_range: Tuple[int, int] = (50, 95),
        quality_step: int = 5,
        ghost_threshold: float = 0.15,
        compression_threshold: float = 0.1
    ):
        """
        Initialize JPEG ghost detector.
        
        Args:
            quality_range: Range of JPEG qualities to test for ghost detection
            quality_step: Step size for quality testing
            ghost_threshold: Threshold for detecting ghost artifacts
            compression_threshold: Threshold for detecting double compression
        """
        self.quality_range = quality_range
        self.quality_step = quality_step
        self.ghost_threshold = ghost_threshold
        self.compression_threshold = compression_threshold
        
        # Validate parameters
        if not (1 <= quality_range[0] <= quality_range[1] <= 100):
            raise ValueError(f"Invalid quality range: {quality_range}")
        if not (1 <= quality_step <= 20):
            raise ValueError(f"Quality step must be between 1-20, got {quality_step}")
        if not (0.0 <= ghost_threshold <= 1.0):
            raise ValueError(f"Ghost threshold must be between 0.0-1.0, got {ghost_threshold}")
        if not (0.0 <= compression_threshold <= 1.0):
            raise ValueError(f"Compression threshold must be between 0.0-1.0, got {compression_threshold}")
    
    def analyze(
        self,
        image_array: np.ndarray,
        image_format: str = "JPEG"
    ) -> DetectionScore:
        """
        Perform JPEG ghost analysis on the image.
        
        Args:
            image_array: Input image as numpy array
            image_format: Original image format
            
        Returns:
            DetectionScore with JPEG ghost analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # JPEG ghost detection works best on JPEG images
            if image_format.upper() not in ["JPEG", "JPG"]:
                logger.warning(f"JPEG ghost detection is most effective on JPEG images, got {image_format}")
            
            # Perform ghost detection analysis
            ghost_analysis = self._detect_jpeg_ghosts(image_array)
            
            # Analyze quantization tables for double compression
            quantization_analysis = self._analyze_quantization_patterns(image_array)
            
            # Reconstruct compression history
            compression_history = self._reconstruct_compression_history(image_array)
            
            # Calculate overall scores
            ghost_score = ghost_analysis['ghost_score']
            compression_score = quantization_analysis['compression_score']
            
            # Combine scores with weights
            tampering_probability = min(
                0.6 * ghost_score + 0.4 * compression_score,
                1.0
            )
            
            # Calculate confidence based on detection strength
            confidence = min(
                0.5 * (ghost_score + compression_score) + 0.3,
                1.0
            )
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.JPEG_GHOST_DETECTION,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=ghost_analysis.get('ghost_regions'),
                processing_time=processing_time,
                additional_info={
                    'ghost_score': ghost_score,
                    'compression_score': compression_score,
                    'ghost_qualities': ghost_analysis.get('ghost_qualities', []),
                    'quality_scores': ghost_analysis.get('quality_scores', []),
                    'tested_qualities': ghost_analysis.get('tested_qualities', []),
                    'compression_artifacts': quantization_analysis.get('artifacts', []),
                    'block_score_mean': quantization_analysis.get('block_score_mean', 0.0),
                    'block_score_std': quantization_analysis.get('block_score_std', 0.0),
                    'num_suspicious_blocks': quantization_analysis.get('num_suspicious_blocks', 0),
                    'compression_history': compression_history,
                    'num_ghost_regions': len(ghost_analysis.get('ghost_regions', [])),
                    'double_compression_detected': bool(compression_score > self.compression_threshold),
                    'ghost_artifacts_detected': bool(ghost_score > self.ghost_threshold),
                    'primary_quality_estimate': compression_history.get('primary_quality'),
                    'secondary_quality_estimate': compression_history.get('secondary_quality')
                }
            )
            
        except Exception as e:
            logger.error(f"JPEG ghost analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.JPEG_GHOST_DETECTION,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    'error': str(e),
                    'status': 'failed'
                }
            )
    
    def _detect_jpeg_ghosts(self, image_array: np.ndarray) -> Dict[str, Any]:
        """
        Detect JPEG ghost artifacts by recompressing at different qualities.
        
        Args:
            image_array: Original image array
            
        Returns:
            Dictionary with ghost detection results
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
                pil_image = pil_image.convert('RGB')
            
            ghost_scores = []
            ghost_qualities = []
            ghost_regions = []
            
            # Test different JPEG qualities
            for quality in range(self.quality_range[0], self.quality_range[1] + 1, self.quality_step):
                # Recompress at test quality
                buffer = BytesIO()
                pil_image.save(buffer, format='JPEG', quality=quality)
                buffer.seek(0)
                
                # Load recompressed image
                recompressed = Image.open(buffer)
                recompressed_array = np.array(recompressed)
                
                # Calculate difference (ghost image)
                ghost_diff = np.abs(
                    image_array[:, :, :3].astype(np.float32) - 
                    recompressed_array.astype(np.float32)
                )
                
                # Calculate ghost score for this quality
                ghost_score = self._calculate_ghost_score(ghost_diff)
                ghost_scores.append(ghost_score)
                
                # If ghost score is significant, this might be the original compression quality
                if ghost_score < self.ghost_threshold:
                    ghost_qualities.append(quality)
                    
                    # Find ghost regions for this quality
                    regions = self._find_ghost_regions(ghost_diff)
                    if regions:
                        ghost_regions.extend(regions)
            
            # Calculate overall ghost score
            if ghost_scores:
                # Look for minimum in ghost scores (indicates original quality)
                min_score_idx = np.argmin(ghost_scores)
                min_score = ghost_scores[min_score_idx]
                
                # Calculate relative ghost strength
                mean_score = np.mean(ghost_scores)
                ghost_strength = max(0.0, (mean_score - min_score) / (mean_score + 1e-6))
                
                overall_ghost_score = min(ghost_strength, 1.0)
            else:
                overall_ghost_score = 0.0
            
            return {
                'ghost_score': overall_ghost_score,
                'ghost_qualities': ghost_qualities,
                'ghost_regions': ghost_regions[:10],  # Limit to top 10 regions
                'quality_scores': ghost_scores,
                'tested_qualities': list(range(self.quality_range[0], self.quality_range[1] + 1, self.quality_step))
            }
            
        except Exception as e:
            logger.error(f"Failed to detect JPEG ghosts: {str(e)}")
            return {
                'ghost_score': 0.0,
                'ghost_qualities': [],
                'ghost_regions': [],
                'error': str(e)
            }
    
    def _calculate_ghost_score(self, ghost_diff: np.ndarray) -> float:
        """
        Calculate ghost score from difference image.
        
        Args:
            ghost_diff: Difference image array
            
        Returns:
            Ghost score between 0.0 and 1.0
        """
        try:
            # Convert to grayscale for analysis
            if len(ghost_diff.shape) == 3:
                ghost_gray = cv2.cvtColor(ghost_diff.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                ghost_gray = ghost_diff.astype(np.uint8)
            
            # Calculate various metrics
            mean_diff = np.mean(ghost_gray)
            std_diff = np.std(ghost_gray)
            max_diff = np.max(ghost_gray)
            
            # Calculate histogram
            hist, _ = np.histogram(ghost_gray, bins=256, range=(0, 256))
            hist_normalized = hist / np.sum(hist)
            
            # Calculate entropy
            entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
            
            # Edge detection on ghost image
            edges = cv2.Canny(ghost_gray, 30, 100)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Combine metrics into ghost score
            # Lower values indicate better match (less ghosting)
            intensity_score = min(mean_diff / 20.0, 1.0)
            variance_score = min(std_diff / 15.0, 1.0)
            entropy_score = min(entropy / 6.0, 1.0)
            edge_score = min(edge_density * 5.0, 1.0)
            
            # Weighted combination (lower is better for ghost detection)
            ghost_score = (
                0.4 * intensity_score +
                0.3 * variance_score +
                0.2 * entropy_score +
                0.1 * edge_score
            )
            
            return min(ghost_score, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to calculate ghost score: {str(e)}")
            return 1.0  # Return high score on error
    
    def _find_ghost_regions(
        self,
        ghost_diff: np.ndarray,
        min_region_size: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Find regions with significant ghost artifacts.
        
        Args:
            ghost_diff: Ghost difference image
            min_region_size: Minimum size for ghost regions
            
        Returns:
            List of ghost regions with metadata
        """
        try:
            # Convert to grayscale
            if len(ghost_diff.shape) == 3:
                ghost_gray = cv2.cvtColor(ghost_diff.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                ghost_gray = ghost_diff.astype(np.uint8)
            
            # Threshold to find significant differences
            threshold_value = np.mean(ghost_gray) + 1.5 * np.std(ghost_gray)
            threshold_value = min(threshold_value, 100)  # Cap at reasonable value
            
            _, binary_mask = cv2.threshold(
                ghost_gray,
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
            
            ghost_regions = []
            
            for contour in contours:
                # Filter by area
                area = cv2.contourArea(contour)
                if area < min_region_size:
                    continue
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate region statistics
                region_mask = np.zeros_like(ghost_gray)
                cv2.fillPoly(region_mask, [contour], 255)
                region_pixels = ghost_gray[region_mask > 0]
                
                if len(region_pixels) > 0:
                    region_mean = np.mean(region_pixels)
                    region_std = np.std(region_pixels)
                    
                    ghost_regions.append({
                        "x": int(x),
                        "y": int(y),
                        "width": int(w),
                        "height": int(h),
                        "area": int(area),
                        "mean_intensity": float(region_mean),
                        "std_intensity": float(region_std),
                        "ghost_strength": float(region_mean / 255.0)
                    })
            
            # Sort by ghost strength (highest first)
            ghost_regions.sort(key=lambda r: r["ghost_strength"], reverse=True)
            
            return ghost_regions
            
        except Exception as e:
            logger.error(f"Failed to find ghost regions: {str(e)}")
            return []
    
    def _analyze_quantization_patterns(self, image_array: np.ndarray) -> Dict[str, Any]:
        """
        Analyze quantization patterns for double compression detection.
        
        Args:
            image_array: Original image array
            
        Returns:
            Dictionary with quantization analysis results
        """
        try:
            # Convert to grayscale for DCT analysis
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array
            
            # Perform DCT analysis on 8x8 blocks
            height, width = gray_image.shape
            compression_artifacts = []
            block_scores = []
            
            # Process image in 8x8 blocks (JPEG standard)
            for y in range(0, height - 8, 8):
                for x in range(0, width - 8, 8):
                    block = gray_image[y:y+8, x:x+8].astype(np.float32)
                    
                    # Perform DCT
                    dct_block = cv2.dct(block)
                    
                    # Analyze DCT coefficients for quantization artifacts
                    block_score = self._analyze_dct_block(dct_block)
                    block_scores.append(block_score)
                    
                    # If block shows strong quantization artifacts, record it
                    if block_score > self.compression_threshold * 2:
                        compression_artifacts.append({
                            'x': int(x),
                            'y': int(y),
                            'score': float(block_score)
                        })
            
            # Calculate overall compression score
            if block_scores:
                compression_score = np.mean(block_scores)
                compression_variance = np.std(block_scores)
                
                # High variance in block scores indicates inconsistent compression
                final_score = min(compression_score + 0.3 * compression_variance, 1.0)
            else:
                final_score = 0.0
            
            return {
                'compression_score': final_score,
                'artifacts': compression_artifacts[:20],  # Limit to top 20
                'block_score_mean': np.mean(block_scores) if block_scores else 0.0,
                'block_score_std': np.std(block_scores) if block_scores else 0.0,
                'num_suspicious_blocks': len(compression_artifacts)
            }
            
        except Exception as e:
            logger.error(f"Failed to analyze quantization patterns: {str(e)}")
            return {
                'compression_score': 0.0,
                'artifacts': [],
                'error': str(e)
            }
    
    def _analyze_dct_block(self, dct_block: np.ndarray) -> float:
        """
        Analyze DCT block for quantization artifacts.
        
        Args:
            dct_block: 8x8 DCT coefficient block
            
        Returns:
            Score indicating quantization artifacts (0.0 to 1.0)
        """
        try:
            # Analyze coefficient distribution
            coeffs = dct_block.flatten()
            
            # Remove DC component
            ac_coeffs = coeffs[1:]
            
            # Calculate various metrics
            zero_ratio = np.sum(np.abs(ac_coeffs) < 1e-6) / len(ac_coeffs)
            
            # Analyze coefficient histogram for quantization steps
            hist, bins = np.histogram(ac_coeffs[ac_coeffs != 0], bins=50)
            
            # Look for periodic patterns in histogram (indicates quantization)
            if len(hist) > 10:
                # Use FFT to detect periodic patterns
                fft_hist = np.abs(fft.fft(hist))
                
                # Find peaks in FFT (periodic patterns)
                peaks, _ = find_peaks(fft_hist[1:len(fft_hist)//2], height=np.max(fft_hist) * 0.1)
                
                periodicity_score = min(len(peaks) / 5.0, 1.0)
            else:
                periodicity_score = 0.0
            
            # High-frequency coefficient analysis
            high_freq_coeffs = dct_block[4:, 4:].flatten()
            high_freq_energy = np.sum(high_freq_coeffs ** 2)
            high_freq_score = min(high_freq_energy / 1000.0, 1.0)
            
            # Combine metrics
            quantization_score = (
                0.4 * zero_ratio +
                0.4 * periodicity_score +
                0.2 * (1.0 - high_freq_score)  # Less high-freq energy indicates compression
            )
            
            return min(quantization_score, 1.0)
            
        except Exception as e:
            logger.error(f"Failed to analyze DCT block: {str(e)}")
            return 0.0
    
    def _reconstruct_compression_history(self, image_array: np.ndarray) -> Dict[str, Any]:
        """
        Reconstruct compression history to identify editing workflows.
        
        Args:
            image_array: Original image array
            
        Returns:
            Dictionary with compression history analysis
        """
        try:
            # Convert to PIL Image for compression testing
            if len(image_array.shape) == 3:
                if image_array.shape[2] == 3:
                    pil_image = Image.fromarray(image_array.astype(np.uint8), 'RGB')
                else:
                    rgb_array = image_array[:, :, :3]
                    pil_image = Image.fromarray(rgb_array.astype(np.uint8), 'RGB')
            else:
                pil_image = Image.fromarray(image_array.astype(np.uint8), 'L')
                pil_image = pil_image.convert('RGB')
            
            # Test compression at different qualities to find likely original
            quality_errors = []
            
            for quality in range(50, 100, 5):
                # Compress and decompress
                buffer = BytesIO()
                pil_image.save(buffer, format='JPEG', quality=quality)
                buffer.seek(0)
                
                recompressed = Image.open(buffer)
                recompressed_array = np.array(recompressed)
                
                # Calculate reconstruction error
                error = np.mean(np.abs(
                    image_array[:, :, :3].astype(np.float32) - 
                    recompressed_array.astype(np.float32)
                ))
                
                quality_errors.append((quality, error))
            
            # Find quality with minimum error (likely original compression)
            quality_errors.sort(key=lambda x: x[1])
            primary_quality = quality_errors[0][0]
            primary_error = quality_errors[0][1]
            
            # Look for secondary compression evidence
            secondary_quality = None
            compression_layers = 1
            
            # If the minimum error is still significant, look for double compression
            if primary_error > 5.0:  # Threshold for significant error
                # Test for secondary compression
                for quality in range(primary_quality + 10, 100, 5):
                    buffer1 = BytesIO()
                    pil_image.save(buffer1, format='JPEG', quality=primary_quality)
                    buffer1.seek(0)
                    
                    intermediate = Image.open(buffer1)
                    
                    buffer2 = BytesIO()
                    intermediate.save(buffer2, format='JPEG', quality=quality)
                    buffer2.seek(0)
                    
                    double_compressed = Image.open(buffer2)
                    double_array = np.array(double_compressed)
                    
                    double_error = np.mean(np.abs(
                        image_array[:, :, :3].astype(np.float32) - 
                        double_array.astype(np.float32)
                    ))
                    
                    if double_error < primary_error * 0.8:  # Significant improvement
                        secondary_quality = quality
                        compression_layers = 2
                        break
            
            # Analyze editing workflow
            workflow_analysis = self._analyze_editing_workflow(
                primary_quality, secondary_quality, primary_error
            )
            
            return {
                'primary_quality': primary_quality,
                'secondary_quality': secondary_quality,
                'compression_layers': compression_layers,
                'primary_error': float(primary_error),
                'workflow_analysis': workflow_analysis,
                'double_compression_evidence': compression_layers > 1,
                'quality_error_curve': [(q, float(e)) for q, e in quality_errors[:5]]
            }
            
        except Exception as e:
            logger.error(f"Failed to reconstruct compression history: {str(e)}")
            return {
                'primary_quality': None,
                'secondary_quality': None,
                'compression_layers': 1,
                'error': str(e)
            }
    
    def _analyze_editing_workflow(
        self,
        primary_quality: int,
        secondary_quality: Optional[int],
        error: float
    ) -> Dict[str, Any]:
        """
        Analyze likely editing workflow based on compression history.
        
        Args:
            primary_quality: Primary compression quality
            secondary_quality: Secondary compression quality (if any)
            error: Reconstruction error
            
        Returns:
            Dictionary with workflow analysis
        """
        workflow = {
            'likely_edited': False,
            'editing_confidence': 0.0,
            'workflow_type': 'original',
            'indicators': []
        }
        
        try:
            # High reconstruction error indicates editing
            if error > 10.0:
                workflow['likely_edited'] = True
                workflow['editing_confidence'] += 0.3
                workflow['indicators'].append('High reconstruction error')
            
            # Double compression indicates editing
            if secondary_quality is not None:
                workflow['likely_edited'] = True
                workflow['editing_confidence'] += 0.5
                workflow['workflow_type'] = 'double_compressed'
                workflow['indicators'].append('Double compression detected')
                
                # Analyze compression pattern
                if secondary_quality > primary_quality:
                    workflow['indicators'].append('Quality increase suggests re-editing')
                    workflow['editing_confidence'] += 0.2
                else:
                    workflow['indicators'].append('Quality decrease suggests re-saving')
            
            # Very low primary quality suggests heavy editing
            if primary_quality < 60:
                workflow['editing_confidence'] += 0.2
                workflow['indicators'].append('Low quality suggests heavy compression')
            
            # Very high primary quality with high error suggests tampering
            if primary_quality > 90 and error > 5.0:
                workflow['likely_edited'] = True
                workflow['editing_confidence'] += 0.3
                workflow['indicators'].append('High quality with high error suggests tampering')
            
            # Cap confidence at 1.0
            workflow['editing_confidence'] = min(workflow['editing_confidence'], 1.0)
            
            return workflow
            
        except Exception as e:
            logger.error(f"Failed to analyze editing workflow: {str(e)}")
            return workflow