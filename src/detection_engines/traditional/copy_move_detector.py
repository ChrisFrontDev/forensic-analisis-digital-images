"""Copy-move detection for image tampering detection."""

import logging
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from ...models import DetectionScore, DetectionMethod, ValidationError

# Import settings with fallback for testing
try:
    from ...config.settings import settings
except ImportError:
    # Fallback settings for testing
    class MockSettings:
        class forensics:
            sift_features = 1000
            match_threshold = 0.7
    settings = MockSettings()

logger = logging.getLogger(__name__)


class CopyMoveDetector:
    """Copy-move detection using SIFT/ORB feature matching."""
    
    def __init__(
        self,
        feature_detector: str = 'SIFT',
        max_features: int = None,
        match_threshold: float = None,
        min_match_count: int = 10,
        distance_threshold: float = 50.0,
        cluster_eps: float = 20.0,
        min_cluster_size: int = 5
    ):
        """
        Initialize copy-move detector.
        
        Args:
            feature_detector: Feature detector type ('SIFT', 'ORB', 'AKAZE')
            max_features: Maximum number of features to detect
            match_threshold: Threshold for feature matching
            min_match_count: Minimum matches required for copy-move detection
            distance_threshold: Maximum distance for valid matches
            cluster_eps: DBSCAN clustering epsilon parameter
            min_cluster_size: Minimum cluster size for copy-move regions
        """
        self.feature_detector_type = feature_detector.upper()
        self.max_features = max_features if max_features is not None else settings.forensics.sift_features
        self.match_threshold = match_threshold if match_threshold is not None else settings.forensics.match_threshold
        self.min_match_count = min_match_count
        self.distance_threshold = distance_threshold
        self.cluster_eps = cluster_eps
        self.min_cluster_size = min_cluster_size
        
        # Initialize feature detector
        self.detector = self._create_feature_detector()
        
        # Validate parameters
        if self.max_features <= 0:
            raise ValueError(f"Max features must be positive, got {self.max_features}")
        if not 0.0 <= self.match_threshold <= 1.0:
            raise ValueError(f"Match threshold must be between 0.0-1.0, got {self.match_threshold}")
        if self.min_match_count <= 0:
            raise ValueError(f"Min match count must be positive, got {self.min_match_count}")
        if self.distance_threshold <= 0:
            raise ValueError(f"Distance threshold must be positive, got {self.distance_threshold}")
        if self.cluster_eps <= 0:
            raise ValueError(f"Cluster eps must be positive, got {self.cluster_eps}")
        if self.min_cluster_size <= 0:
            raise ValueError(f"Min cluster size must be positive, got {self.min_cluster_size}")
    
    def _create_feature_detector(self):
        """Create the specified feature detector."""
        try:
            if self.feature_detector_type == 'SIFT':
                return cv2.SIFT_create(nfeatures=self.max_features)
            elif self.feature_detector_type == 'ORB':
                return cv2.ORB_create(nfeatures=self.max_features)
            elif self.feature_detector_type == 'AKAZE':
                return cv2.AKAZE_create()
            else:
                logger.warning(f"Unknown detector {self.feature_detector_type}, using SIFT")
                return cv2.SIFT_create(nfeatures=self.max_features)
        except Exception as e:
            logger.error(f"Failed to create {self.feature_detector_type} detector: {str(e)}")
            # Fallback to ORB if SIFT fails
            return cv2.ORB_create(nfeatures=self.max_features)
    
    def analyze(self, image_array: np.ndarray) -> DetectionScore:
        """
        Perform copy-move detection on the image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            DetectionScore with copy-move analysis results
        """
        start_time = time.time()
        
        try:
            # Validate input
            if image_array is None or image_array.size == 0:
                raise ValidationError("Image array is empty", "empty_image")
            
            # Convert to grayscale for feature detection
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
            
            # Ensure proper data type
            if gray_image.dtype != np.uint8:
                gray_image = (gray_image * 255).astype(np.uint8)
            
            # Detect keypoints and compute descriptors
            keypoints, descriptors = self.detector.detectAndCompute(gray_image, None)
            
            if descriptors is None or len(keypoints) < self.min_match_count * 2:
                # Not enough features for copy-move detection
                processing_time = time.time() - start_time
                return DetectionScore(
                    method=DetectionMethod.COPY_MOVE_DETECTION,
                    confidence=0.3,  # Low confidence due to insufficient features
                    tampering_probability=0.0,
                    detected_regions=None,
                    processing_time=processing_time,
                    additional_info={
                        'num_keypoints': len(keypoints) if keypoints else 0,
                        'status': 'insufficient_features',
                        'detector_type': self.feature_detector_type,
                        'match_threshold': self.match_threshold,
                        'distance_threshold': self.distance_threshold
                    }
                )
            
            # Find matches within the same image
            matches = self._find_self_matches(descriptors)
            
            if len(matches) < self.min_match_count:
                # Not enough matches for copy-move detection
                processing_time = time.time() - start_time
                return DetectionScore(
                    method=DetectionMethod.COPY_MOVE_DETECTION,
                    confidence=0.4,
                    tampering_probability=0.0,
                    detected_regions=None,
                    processing_time=processing_time,
                    additional_info={
                        'num_keypoints': len(keypoints),
                        'num_matches': len(matches),
                        'status': 'insufficient_matches',
                        'detector_type': self.feature_detector_type,
                        'match_threshold': self.match_threshold,
                        'distance_threshold': self.distance_threshold
                    }
                )
            
            # Filter matches by distance and geometric constraints
            valid_matches = self._filter_matches(matches, keypoints)
            
            if len(valid_matches) < self.min_match_count:
                processing_time = time.time() - start_time
                return DetectionScore(
                    method=DetectionMethod.COPY_MOVE_DETECTION,
                    confidence=0.5,
                    tampering_probability=0.1,
                    detected_regions=None,
                    processing_time=processing_time,
                    additional_info={
                        'num_keypoints': len(keypoints),
                        'num_raw_matches': len(matches),
                        'num_valid_matches': len(valid_matches),
                        'status': 'insufficient_valid_matches',
                        'detector_type': self.feature_detector_type,
                        'match_threshold': self.match_threshold,
                        'distance_threshold': self.distance_threshold
                    }
                )
            
            # Cluster matches to find copy-move regions
            copy_move_regions = self._cluster_matches(valid_matches, keypoints)
            
            # Calculate scores
            tampering_probability = min(len(copy_move_regions) * 0.3, 1.0)
            confidence = min(0.6 + len(copy_move_regions) * 0.1, 1.0)
            
            # Filter out false positives
            filtered_regions = self._filter_false_positives(copy_move_regions, gray_image.shape)
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.COPY_MOVE_DETECTION,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=filtered_regions if filtered_regions else None,
                processing_time=processing_time,
                additional_info={
                    'num_keypoints': len(keypoints),
                    'num_raw_matches': len(matches),
                    'num_valid_matches': len(valid_matches),
                    'num_copy_move_regions': len(copy_move_regions),
                    'num_filtered_regions': len(filtered_regions),
                    'detector_type': self.feature_detector_type,
                    'match_threshold': self.match_threshold,
                    'distance_threshold': self.distance_threshold
                }
            )
            
        except Exception as e:
            logger.error(f"Copy-move detection failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.COPY_MOVE_DETECTION,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    'error': str(e),
                    'status': 'failed',
                    'detector_type': self.feature_detector_type
                }
            )
    
    def _find_self_matches(self, descriptors: np.ndarray) -> List[cv2.DMatch]:
        """Find matches within the same image."""
        try:
            # Create matcher
            if self.feature_detector_type == 'ORB':
                # Use Hamming distance for binary descriptors
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            else:
                # Use L2 distance for float descriptors
                matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            
            # Find k=2 nearest neighbors for each descriptor
            knn_matches = matcher.knnMatch(descriptors, descriptors, k=3)  # k=3 to exclude self-match
            
            # Apply Lowe's ratio test and filter self-matches
            good_matches = []
            for matches in knn_matches:
                if len(matches) >= 3:  # Need at least 3 matches (including self)
                    # Skip the first match (self-match) and apply ratio test to others
                    match1, match2 = matches[1], matches[2]
                    if match1.distance < self.match_threshold * match2.distance:
                        # Ensure it's not a self-match or very close match
                        if abs(match1.queryIdx - match1.trainIdx) > 1:
                            good_matches.append(match1)
            
            return good_matches
            
        except Exception as e:
            logger.error(f"Failed to find self matches: {str(e)}")
            return []
    
    def _filter_matches(
        self, 
        matches: List[cv2.DMatch], 
        keypoints: List[cv2.KeyPoint]
    ) -> List[cv2.DMatch]:
        """Filter matches by distance and geometric constraints."""
        try:
            valid_matches = []
            
            for match in matches:
                kp1 = keypoints[match.queryIdx]
                kp2 = keypoints[match.trainIdx]
                
                # Calculate Euclidean distance between keypoints
                distance = np.sqrt((kp1.pt[0] - kp2.pt[0])**2 + (kp1.pt[1] - kp2.pt[1])**2)
                
                # Filter by distance threshold
                if self.distance_threshold < distance < min(1000, self.distance_threshold * 10):
                    # Ensure keypoints are not too close (likely noise) or too far (unlikely copy-move)
                    valid_matches.append(match)
            
            return valid_matches
            
        except Exception as e:
            logger.error(f"Failed to filter matches: {str(e)}")
            return matches  # Return original matches if filtering fails
    
    def _cluster_matches(
        self, 
        matches: List[cv2.DMatch], 
        keypoints: List[cv2.KeyPoint]
    ) -> List[Dict[str, Any]]:
        """Cluster matches to find copy-move regions."""
        try:
            if len(matches) < self.min_cluster_size:
                return []
            
            # Extract match coordinates
            src_points = []
            dst_points = []
            
            for match in matches:
                kp1 = keypoints[match.queryIdx]
                kp2 = keypoints[match.trainIdx]
                src_points.append([kp1.pt[0], kp1.pt[1]])
                dst_points.append([kp2.pt[0], kp2.pt[1]])
            
            src_points = np.array(src_points)
            dst_points = np.array(dst_points)
            
            # Calculate displacement vectors
            displacements = dst_points - src_points
            
            # Cluster displacement vectors using DBSCAN
            clustering = DBSCAN(eps=self.cluster_eps, min_samples=self.min_cluster_size)
            cluster_labels = clustering.fit_predict(displacements)
            
            # Extract copy-move regions from clusters
            copy_move_regions = []
            unique_labels = set(cluster_labels)
            
            for label in unique_labels:
                if label == -1:  # Noise points
                    continue
                
                # Get points in this cluster
                cluster_mask = cluster_labels == label
                cluster_src_points = src_points[cluster_mask]
                cluster_dst_points = dst_points[cluster_mask]
                
                if len(cluster_src_points) >= self.min_cluster_size:
                    # Calculate bounding boxes for source and destination regions
                    src_bbox = self._calculate_bounding_box(cluster_src_points)
                    dst_bbox = self._calculate_bounding_box(cluster_dst_points)
                    
                    # Calculate displacement vector for this cluster
                    mean_displacement = np.mean(displacements[cluster_mask], axis=0)
                    
                    copy_move_regions.append({
                        'source_region': src_bbox,
                        'copied_region': dst_bbox,
                        'displacement': {
                            'dx': float(mean_displacement[0]),
                            'dy': float(mean_displacement[1])
                        },
                        'num_matches': int(np.sum(cluster_mask)),
                        'cluster_id': int(label),
                        'confidence': min(np.sum(cluster_mask) / 20.0, 1.0)  # Confidence based on match count
                    })
            
            return copy_move_regions
            
        except Exception as e:
            logger.error(f"Failed to cluster matches: {str(e)}")
            return []
    
    def _calculate_bounding_box(self, points: np.ndarray) -> Dict[str, int]:
        """Calculate bounding box for a set of points."""
        if len(points) == 0:
            return {'x': 0, 'y': 0, 'width': 0, 'height': 0}
        
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        
        # Add some padding
        padding = 10
        
        return {
            'x': max(0, int(min_x - padding)),
            'y': max(0, int(min_y - padding)),
            'width': int(max_x - min_x + 2 * padding),
            'height': int(max_y - min_y + 2 * padding)
        }
    
    def _filter_false_positives(
        self, 
        regions: List[Dict[str, Any]], 
        image_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """Filter out false positive copy-move detections."""
        try:
            filtered_regions = []
            h, w = image_shape
            
            for region in regions:
                src_bbox = region['source_region']
                dst_bbox = region['copied_region']
                
                # Check if bounding boxes are within image bounds
                if (src_bbox['x'] + src_bbox['width'] > w or 
                    src_bbox['y'] + src_bbox['height'] > h or
                    dst_bbox['x'] + dst_bbox['width'] > w or 
                    dst_bbox['y'] + dst_bbox['height'] > h):
                    continue
                
                # Check minimum region size
                min_size = 20
                if (src_bbox['width'] < min_size or src_bbox['height'] < min_size or
                    dst_bbox['width'] < min_size or dst_bbox['height'] < min_size):
                    continue
                
                # Check displacement magnitude (should be reasonable)
                displacement = region['displacement']
                displacement_magnitude = np.sqrt(displacement['dx']**2 + displacement['dy']**2)
                
                if displacement_magnitude < 30 or displacement_magnitude > min(w, h) * 0.8:
                    continue  # Too small or too large displacement
                
                # Check overlap between source and destination regions
                overlap_ratio = self._calculate_overlap_ratio(src_bbox, dst_bbox)
                if overlap_ratio > 0.5:  # Too much overlap indicates false positive
                    continue
                
                # Add region type and format for output
                formatted_region = {
                    'x': src_bbox['x'],
                    'y': src_bbox['y'],
                    'width': src_bbox['width'],
                    'height': src_bbox['height'],
                    'anomaly_type': 'copy_move_source',
                    'copied_to': {
                        'x': dst_bbox['x'],
                        'y': dst_bbox['y'],
                        'width': dst_bbox['width'],
                        'height': dst_bbox['height']
                    },
                    'displacement_x': displacement['dx'],
                    'displacement_y': displacement['dy'],
                    'displacement_magnitude': displacement_magnitude,
                    'num_matches': region['num_matches'],
                    'region_confidence': region['confidence']
                }
                
                filtered_regions.append(formatted_region)
            
            return filtered_regions
            
        except Exception as e:
            logger.error(f"Failed to filter false positives: {str(e)}")
            return regions  # Return original regions if filtering fails
    
    def _calculate_overlap_ratio(
        self, 
        bbox1: Dict[str, int], 
        bbox2: Dict[str, int]
    ) -> float:
        """Calculate overlap ratio between two bounding boxes."""
        try:
            # Calculate intersection
            x1 = max(bbox1['x'], bbox2['x'])
            y1 = max(bbox1['y'], bbox2['y'])
            x2 = min(bbox1['x'] + bbox1['width'], bbox2['x'] + bbox2['width'])
            y2 = min(bbox1['y'] + bbox1['height'], bbox2['y'] + bbox2['height'])
            
            if x2 <= x1 or y2 <= y1:
                return 0.0  # No intersection
            
            intersection_area = (x2 - x1) * (y2 - y1)
            
            # Calculate union
            area1 = bbox1['width'] * bbox1['height']
            area2 = bbox2['width'] * bbox2['height']
            union_area = area1 + area2 - intersection_area
            
            return intersection_area / union_area if union_area > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Failed to calculate overlap ratio: {str(e)}")
            return 0.0
    
    def get_feature_matches_visualization(
        self, 
        image_array: np.ndarray
    ) -> Optional[Tuple[List[cv2.KeyPoint], List[cv2.DMatch]]]:
        """Get feature matches for visualization purposes."""
        try:
            # Convert to grayscale
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array.copy()
            
            if gray_image.dtype != np.uint8:
                gray_image = (gray_image * 255).astype(np.uint8)
            
            # Detect features
            keypoints, descriptors = self.detector.detectAndCompute(gray_image, None)
            
            if descriptors is None:
                return None
            
            # Find matches
            matches = self._find_self_matches(descriptors)
            valid_matches = self._filter_matches(matches, keypoints)
            
            return keypoints, valid_matches
            
        except Exception as e:
            logger.error(f"Failed to get feature matches for visualization: {str(e)}")
            return None