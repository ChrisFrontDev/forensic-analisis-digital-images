"""Metadata analysis detector for image tampering detection."""

import logging
import re
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Any, Tuple

from ...models import DetectionScore, DetectionMethod, ImageMetadata

logger = logging.getLogger(__name__)


class MetadataAnalyzer:
    """Metadata analysis detector for EXIF tampering detection."""
    
    # Known editing software signatures
    EDITING_SOFTWARE = {
        'adobe_photoshop': [
            'adobe photoshop', 'photoshop', 'ps cc', 'ps cs',
            'adobe imageready', 'imageready'
        ],
        'gimp': ['gimp', 'gnu image manipulation program'],
        'paint_net': ['paint.net', 'paintnet'],
        'canva': ['canva'],
        'pixlr': ['pixlr'],
        'photoscape': ['photoscape'],
        'lightroom': ['lightroom', 'adobe lightroom'],
        'capture_one': ['capture one', 'captureone'],
        'luminar': ['luminar', 'skylum'],
        'affinity': ['affinity photo', 'affinity designer'],
        'corel': ['corel', 'paintshop', 'coreldraw'],
        'online_editors': [
            'fotor', 'befunky', 'photopea', 'remove.bg',
            'background eraser', 'cutout.pro'
        ]
    }
    
    # Suspicious software patterns (more likely to indicate tampering)
    SUSPICIOUS_SOFTWARE = {
        'editing_tools', 'adobe_photoshop', 'gimp', 'paint_net',
        'online_editors', 'canva', 'pixlr'
    }
    
    # Camera manufacturers and their typical software
    CAMERA_SOFTWARE = {
        'canon': ['canon', 'digital photo professional', 'eos utility'],
        'nikon': ['nikon', 'capture nx', 'view nx'],
        'sony': ['sony', 'imaging edge', 'playmemories'],
        'fujifilm': ['fujifilm', 'fuji', 'x raw studio'],
        'olympus': ['olympus', 'workspace', 'viewer'],
        'panasonic': ['panasonic', 'lumix'],
        'pentax': ['pentax', 'digital camera utility'],
        'leica': ['leica', 'lightroom'],
        'samsung': ['samsung'],
        'apple': ['apple', 'ios', 'iphone', 'ipad'],
        'google': ['google', 'pixel', 'android']
    }
    
    def __init__(self, strict_mode: bool = False):
        """
        Initialize metadata analyzer.
        
        Args:
            strict_mode: If True, applies stricter tampering detection rules
        """
        self.strict_mode = strict_mode
    
    def analyze(self, metadata: ImageMetadata) -> DetectionScore:
        """
        Perform metadata analysis on the image.
        
        Args:
            metadata: Image metadata to analyze
            
        Returns:
            DetectionScore with metadata analysis results
        """
        start_time = time.time()
        
        try:
            # Initialize analysis results
            anomalies = []
            suspicion_score = 0.0
            confidence = 0.0
            
            # Analyze software signatures
            software_analysis = self._analyze_software_signatures(metadata)
            anomalies.extend(software_analysis['anomalies'])
            suspicion_score += software_analysis['score']
            
            # Analyze timestamp consistency
            timestamp_analysis = self._analyze_timestamps(metadata)
            anomalies.extend(timestamp_analysis['anomalies'])
            suspicion_score += timestamp_analysis['score']
            
            # Analyze camera model consistency
            camera_analysis = self._analyze_camera_consistency(metadata)
            anomalies.extend(camera_analysis['anomalies'])
            suspicion_score += camera_analysis['score']
            
            # Analyze EXIF completeness
            completeness_analysis = self._analyze_exif_completeness(metadata)
            anomalies.extend(completeness_analysis['anomalies'])
            suspicion_score += completeness_analysis['score']
            
            # Analyze GPS data consistency
            gps_analysis = self._analyze_gps_consistency(metadata)
            anomalies.extend(gps_analysis['anomalies'])
            suspicion_score += gps_analysis['score']
            
            # Calculate final scores
            # Normalize suspicion score (max possible is ~5.0)
            tampering_probability = min(suspicion_score / 3.0, 1.0)
            confidence = min(len(anomalies) * 0.2 + 0.3, 1.0)  # Base confidence + anomaly count
            
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.METADATA_ANALYSIS,
                confidence=confidence,
                tampering_probability=tampering_probability,
                detected_regions=None,  # Metadata analysis doesn't detect spatial regions
                processing_time=processing_time,
                additional_info={
                    'anomalies': anomalies,
                    'anomaly_count': len(anomalies),
                    'suspicion_score': suspicion_score,
                    'software_detected': software_analysis.get('software_detected'),
                    'camera_make_model': f"{metadata.camera_make or 'Unknown'} {metadata.camera_model or 'Unknown'}".strip(),
                    'has_gps': metadata.gps_coordinates is not None,
                    'creation_date': metadata.creation_date.isoformat() if metadata.creation_date else None,
                    'modification_date': metadata.modification_date.isoformat() if metadata.modification_date else None,
                    'strict_mode': self.strict_mode
                }
            )
            
        except Exception as e:
            logger.error(f"Metadata analysis failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return DetectionScore(
                method=DetectionMethod.METADATA_ANALYSIS,
                confidence=0.0,
                tampering_probability=0.0,
                detected_regions=None,
                processing_time=processing_time,
                additional_info={
                    'error': str(e),
                    'status': 'failed'
                }
            )
    
    def _analyze_software_signatures(self, metadata: ImageMetadata) -> Dict[str, Any]:
        """Analyze software signatures in metadata."""
        anomalies = []
        score = 0.0
        software_detected = None
        
        if not metadata.software:
            if self.strict_mode:
                anomalies.append("Missing software information")
                score += 0.2
            return {'anomalies': anomalies, 'score': score, 'software_detected': software_detected}
        
        software_lower = metadata.software.lower()
        software_detected = metadata.software
        
        # Check for editing software
        editing_detected = False
        for category, signatures in self.EDITING_SOFTWARE.items():
            for signature in signatures:
                if signature in software_lower:
                    editing_detected = True
                    if category in self.SUSPICIOUS_SOFTWARE:
                        anomalies.append(f"Editing software detected: {metadata.software}")
                        score += 1.0 if self.strict_mode else 0.7
                    else:
                        anomalies.append(f"Photo processing software detected: {metadata.software}")
                        score += 0.5 if self.strict_mode else 0.3
                    break
            if editing_detected:
                break
        
        # Check for camera-software mismatch
        if metadata.camera_make and not editing_detected:
            camera_make_lower = metadata.camera_make.lower()
            expected_software = False
            
            for manufacturer, expected_sw in self.CAMERA_SOFTWARE.items():
                if manufacturer in camera_make_lower:
                    for expected in expected_sw:
                        if expected in software_lower:
                            expected_software = True
                            break
                    break
            
            if not expected_software and not any(generic in software_lower for generic in ['raw', 'converter', 'lightroom']):
                anomalies.append(f"Software-camera mismatch: {metadata.software} with {metadata.camera_make}")
                score += 0.6
        
        # Check for suspicious version patterns
        if re.search(r'v?\d+\.\d+\.\d+\.\d+', software_lower):
            # Very specific version numbers might indicate tampering tools
            anomalies.append("Suspicious version pattern in software field")
            score += 0.3
        
        return {'anomalies': anomalies, 'score': score, 'software_detected': software_detected}
    
    def _analyze_timestamps(self, metadata: ImageMetadata) -> Dict[str, Any]:
        """Analyze timestamp consistency."""
        anomalies = []
        score = 0.0
        
        if not metadata.creation_date and not metadata.modification_date:
            if self.strict_mode:
                anomalies.append("Missing timestamp information")
                score += 0.3
            return {'anomalies': anomalies, 'score': score}
        
        # Check for future dates
        now = datetime.now()
        if metadata.creation_date and metadata.creation_date > now:
            anomalies.append("Creation date is in the future")
            score += 0.8
        
        if metadata.modification_date and metadata.modification_date > now:
            anomalies.append("Modification date is in the future")
            score += 0.8
        
        # Check timestamp order
        if (metadata.creation_date and metadata.modification_date and 
            metadata.modification_date < metadata.creation_date):
            anomalies.append("Modification date is before creation date")
            score += 0.7
        
        # Check for very old creation dates (before digital cameras were common)
        if metadata.creation_date and metadata.creation_date.year < 1990:
            anomalies.append(f"Suspiciously old creation date: {metadata.creation_date.year}")
            score += 0.5
        
        # Check for round timestamps (might indicate manual editing)
        if metadata.creation_date:
            if (metadata.creation_date.second == 0 and 
                metadata.creation_date.microsecond == 0 and
                metadata.creation_date.minute % 5 == 0):
                anomalies.append("Suspiciously round creation timestamp")
                score += 0.4
        
        # Check for identical creation and modification times (unusual for edited images)
        if (metadata.creation_date and metadata.modification_date and
            metadata.creation_date == metadata.modification_date):
            # This is actually normal for unedited images, so lower score
            if self.strict_mode:
                anomalies.append("Identical creation and modification times")
                score += 0.2
        
        return {'anomalies': anomalies, 'score': score}
    
    def _analyze_camera_consistency(self, metadata: ImageMetadata) -> Dict[str, Any]:
        """Analyze camera make/model consistency."""
        anomalies = []
        score = 0.0
        
        # Check for missing camera information
        if not metadata.camera_make and not metadata.camera_model:
            if self.strict_mode:
                anomalies.append("Missing camera make and model information")
                score += 0.4
            return {'anomalies': anomalies, 'score': score}
        
        # Check for partial camera information
        if metadata.camera_make and not metadata.camera_model:
            anomalies.append("Camera make present but model missing")
            score += 0.3
        elif metadata.camera_model and not metadata.camera_make:
            anomalies.append("Camera model present but make missing")
            score += 0.3
        
        # Check for inconsistent make/model combinations
        if metadata.camera_make and metadata.camera_model:
            make_lower = metadata.camera_make.lower()
            model_lower = metadata.camera_model.lower()
            
            # Check if model contains make (normal) or conflicts
            make_in_model = any(make_part in model_lower for make_part in make_lower.split())
            
            # Known manufacturer prefixes that should appear in model
            manufacturer_prefixes = {
                'canon': ['eos', 'powershot', 'rebel'],
                'nikon': ['d', 'coolpix', 'z'],
                'sony': ['dsc', 'ilce', 'nex'],
                'apple': ['iphone', 'ipad'],
                'samsung': ['galaxy', 'nx', 'sm-'],
                'google': ['pixel']
            }
            
            expected_prefix = False
            for manufacturer, prefixes in manufacturer_prefixes.items():
                if manufacturer in make_lower:
                    expected_prefix = any(prefix in model_lower for prefix in prefixes)
                    break
            
            if not make_in_model and not expected_prefix:
                anomalies.append(f"Inconsistent camera make/model: {metadata.camera_make} {metadata.camera_model}")
                score += 0.6
        
        return {'anomalies': anomalies, 'score': score}
    
    def _analyze_exif_completeness(self, metadata: ImageMetadata) -> Dict[str, Any]:
        """Analyze EXIF data completeness."""
        anomalies = []
        score = 0.0
        
        # Count missing standard EXIF fields
        missing_fields = []
        
        if not metadata.camera_make:
            missing_fields.append('camera_make')
        if not metadata.camera_model:
            missing_fields.append('camera_model')
        if not metadata.creation_date:
            missing_fields.append('creation_date')
        if not metadata.software:
            missing_fields.append('software')
        
        # Calculate completeness score
        total_standard_fields = 4
        missing_count = len(missing_fields)
        completeness_ratio = (total_standard_fields - missing_count) / total_standard_fields
        
        if completeness_ratio < 0.5:
            anomalies.append(f"Low EXIF completeness: {completeness_ratio:.1%}")
            score += 0.8
        elif completeness_ratio < 0.75:
            anomalies.append(f"Moderate EXIF completeness: {completeness_ratio:.1%}")
            score += 0.4
        
        # Check for completely missing EXIF (very suspicious)
        if missing_count == total_standard_fields:
            anomalies.append("No standard EXIF data present")
            score += 1.2
        
        return {'anomalies': anomalies, 'score': score}
    
    def _analyze_gps_consistency(self, metadata: ImageMetadata) -> Dict[str, Any]:
        """Analyze GPS data consistency."""
        anomalies = []
        score = 0.0
        
        if not metadata.gps_coordinates:
            return {'anomalies': anomalies, 'score': score}
        
        try:
            lat = metadata.gps_coordinates.get('latitude', 0)
            lon = metadata.gps_coordinates.get('longitude', 0)
            
            # Check for invalid coordinates
            if not (-90 <= lat <= 90):
                anomalies.append(f"Invalid GPS latitude: {lat}")
                score += 0.7
            
            if not (-180 <= lon <= 180):
                anomalies.append(f"Invalid GPS longitude: {lon}")
                score += 0.7
            
            # Check for null island (0,0) coordinates
            if abs(lat) < 0.001 and abs(lon) < 0.001:
                anomalies.append("GPS coordinates at null island (0,0)")
                score += 0.5
            
            # Check for suspiciously precise coordinates (might be manually entered)
            lat_precision = len(str(lat).split('.')[-1]) if '.' in str(lat) else 0
            lon_precision = len(str(lon).split('.')[-1]) if '.' in str(lon) else 0
            
            if lat_precision > 6 or lon_precision > 6:
                anomalies.append("Suspiciously precise GPS coordinates")
                score += 0.3
            
        except (TypeError, ValueError, KeyError) as e:
            anomalies.append(f"Invalid GPS data format: {str(e)}")
            score += 0.6
        
        return {'anomalies': anomalies, 'score': score}
    
    def get_software_category(self, software: str) -> Optional[str]:
        """Get the category of detected software."""
        if not software:
            return None
        
        software_lower = software.lower()
        for category, signatures in self.EDITING_SOFTWARE.items():
            for signature in signatures:
                if signature in software_lower:
                    return category
        
        return 'unknown'
    
    def is_suspicious_software(self, software: str) -> bool:
        """Check if software is considered suspicious for tampering."""
        category = self.get_software_category(software)
        return category in self.SUSPICIOUS_SOFTWARE if category else False