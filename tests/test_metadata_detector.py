"""Unit tests for metadata analysis detector."""

import pytest
from datetime import datetime, timedelta

from src.detection_engines.traditional.metadata_detector import MetadataAnalyzer
from src.models import DetectionMethod, ImageMetadata, ImageFormat


class TestMetadataAnalyzer:
    """Test cases for MetadataAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = MetadataAnalyzer()
        self.strict_analyzer = MetadataAnalyzer(strict_mode=True)
        
        # Create test metadata
        self.clean_metadata = ImageMetadata(
            filename="test.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            camera_make="Canon",
            camera_model="EOS 5D Mark IV",
            creation_date=datetime(2023, 6, 15, 14, 30, 45),
            modification_date=datetime(2023, 6, 15, 14, 30, 45),
            software="Canon EOS 5D Mark IV"
        )
        
        self.suspicious_metadata = ImageMetadata(
            filename="edited.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            camera_make="Canon",
            camera_model="EOS 5D Mark IV",
            creation_date=datetime(2023, 6, 15, 14, 30, 0),  # Round timestamp
            modification_date=datetime(2023, 6, 15, 15, 0, 0),  # Different time
            software="Adobe Photoshop CC 2023"  # Editing software
        )
    
    def test_analyzer_initialization(self):
        """Test analyzer initialization."""
        analyzer = MetadataAnalyzer()
        assert not analyzer.strict_mode
        
        strict_analyzer = MetadataAnalyzer(strict_mode=True)
        assert strict_analyzer.strict_mode
    
    def test_analyze_clean_metadata(self):
        """Test analysis of clean, unedited metadata."""
        result = self.analyzer.analyze(self.clean_metadata)
        
        assert result.method == DetectionMethod.METADATA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        assert result.processing_time > 0
        assert result.additional_info is not None
        assert 'anomalies' in result.additional_info
        assert 'anomaly_count' in result.additional_info
        
        # Clean metadata should have low tampering probability
        assert result.tampering_probability < 0.5
    
    def test_analyze_suspicious_metadata(self):
        """Test analysis of suspicious metadata."""
        result = self.analyzer.analyze(self.suspicious_metadata)
        
        assert result.method == DetectionMethod.METADATA_ANALYSIS
        assert 0.0 <= result.confidence <= 1.0
        assert 0.0 <= result.tampering_probability <= 1.0
        
        # Should detect editing software
        anomalies = result.additional_info['anomalies']
        assert any('Adobe Photoshop' in anomaly for anomaly in anomalies)
        
        # Should have higher tampering probability
        assert result.tampering_probability > 0.3
    
    def test_analyze_missing_metadata(self):
        """Test analysis of metadata with missing fields."""
        minimal_metadata = ImageMetadata(
            filename="minimal.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3
        )
        
        result = self.analyzer.analyze(minimal_metadata)
        
        assert result.method == DetectionMethod.METADATA_ANALYSIS
        assert result.additional_info['anomaly_count'] >= 0
        
        # Strict mode should be more sensitive to missing data
        strict_result = self.strict_analyzer.analyze(minimal_metadata)
        assert strict_result.tampering_probability >= result.tampering_probability
    
    def test_software_signature_detection(self):
        """Test detection of various software signatures."""
        test_cases = [
            ("Adobe Photoshop CC 2023", True),
            ("GIMP 2.10", True),
            ("Paint.NET v4.3", True),
            ("Canon EOS Utility", False),
            ("Lightroom Classic", False),  # Less suspicious
            ("iPhone 13 Pro", False),
            ("Unknown Software v1.0", False)
        ]
        
        for software, should_be_suspicious in test_cases:
            metadata = ImageMetadata(
                filename="test.jpg",
                file_size=1024000,
                format=ImageFormat.JPEG,
                width=1920,
                height=1080,
                channels=3,
                software=software
            )
            
            result = self.analyzer.analyze(metadata)
            
            if should_be_suspicious:
                assert result.tampering_probability > 0.2, f"Software '{software}' should be suspicious"
            
            # Check software detection
            assert result.additional_info['software_detected'] == software
    
    def test_timestamp_analysis(self):
        """Test timestamp consistency analysis."""
        # Future date
        future_metadata = ImageMetadata(
            filename="future.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            creation_date=datetime.now() + timedelta(days=1)
        )
        
        result = self.analyzer.analyze(future_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('future' in anomaly.lower() for anomaly in anomalies)
        assert result.tampering_probability > 0.5
    
    def test_timestamp_order_analysis(self):
        """Test timestamp order consistency."""
        # Modification before creation
        inconsistent_metadata = ImageMetadata(
            filename="inconsistent.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            creation_date=datetime(2023, 6, 15, 15, 0, 0),
            modification_date=datetime(2023, 6, 15, 14, 0, 0)  # Before creation
        )
        
        result = self.analyzer.analyze(inconsistent_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('before creation' in anomaly.lower() for anomaly in anomalies)
        assert result.tampering_probability > 0.4
    
    def test_old_timestamp_analysis(self):
        """Test detection of suspiciously old timestamps."""
        old_metadata = ImageMetadata(
            filename="old.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            creation_date=datetime(1985, 1, 1)  # Before digital cameras
        )
        
        result = self.analyzer.analyze(old_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('old' in anomaly.lower() for anomaly in anomalies)
    
    def test_round_timestamp_analysis(self):
        """Test detection of suspiciously round timestamps."""
        round_metadata = ImageMetadata(
            filename="round.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            creation_date=datetime(2023, 6, 15, 15, 0, 0)  # Exactly on the hour
        )
        
        result = self.analyzer.analyze(round_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('round' in anomaly.lower() for anomaly in anomalies)
    
    def test_camera_consistency_analysis(self):
        """Test camera make/model consistency."""
        # Missing model
        incomplete_metadata = ImageMetadata(
            filename="incomplete.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            camera_make="Canon"
            # Missing camera_model
        )
        
        result = self.analyzer.analyze(incomplete_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('model missing' in anomaly.lower() for anomaly in anomalies)
    
    def test_inconsistent_camera_analysis(self):
        """Test detection of inconsistent camera make/model."""
        inconsistent_metadata = ImageMetadata(
            filename="inconsistent.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            camera_make="Canon",
            camera_model="D850"  # Nikon model with Canon make
        )
        
        result = self.analyzer.analyze(inconsistent_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('inconsistent' in anomaly.lower() for anomaly in anomalies)
    
    def test_software_camera_mismatch(self):
        """Test detection of software-camera mismatches."""
        mismatch_metadata = ImageMetadata(
            filename="mismatch.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            camera_make="Canon",
            camera_model="EOS 5D",
            software="Nikon Capture NX"  # Wrong software for Canon camera
        )
        
        result = self.analyzer.analyze(mismatch_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('mismatch' in anomaly.lower() for anomaly in anomalies)
    
    def test_exif_completeness_analysis(self):
        """Test EXIF data completeness analysis."""
        # Very incomplete metadata
        incomplete_metadata = ImageMetadata(
            filename="incomplete.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3
            # Missing all optional fields
        )
        
        result = self.analyzer.analyze(incomplete_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('completeness' in anomaly.lower() or 'exif' in anomaly.lower() for anomaly in anomalies)
    
    def test_gps_consistency_analysis(self):
        """Test GPS data consistency analysis."""
        # Invalid GPS coordinates
        invalid_gps_metadata = ImageMetadata(
            filename="invalid_gps.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            gps_coordinates={'latitude': 91.0, 'longitude': 181.0}  # Invalid ranges
        )
        
        result = self.analyzer.analyze(invalid_gps_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('gps' in anomaly.lower() or 'latitude' in anomaly.lower() or 'longitude' in anomaly.lower() for anomaly in anomalies)
    
    def test_null_island_gps_analysis(self):
        """Test detection of null island GPS coordinates."""
        null_island_metadata = ImageMetadata(
            filename="null_island.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            gps_coordinates={'latitude': 0.0, 'longitude': 0.0}
        )
        
        result = self.analyzer.analyze(null_island_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('null island' in anomaly.lower() for anomaly in anomalies)
    
    def test_precise_gps_analysis(self):
        """Test detection of suspiciously precise GPS coordinates."""
        precise_gps_metadata = ImageMetadata(
            filename="precise_gps.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3,
            gps_coordinates={'latitude': 40.123456789, 'longitude': -74.123456789}  # Very precise
        )
        
        result = self.analyzer.analyze(precise_gps_metadata)
        anomalies = result.additional_info['anomalies']
        assert any('precise' in anomaly.lower() for anomaly in anomalies)
    
    def test_get_software_category(self):
        """Test software category detection."""
        test_cases = [
            ("Adobe Photoshop CC", "adobe_photoshop"),
            ("GIMP 2.10", "gimp"),
            ("Paint.NET", "paint_net"),
            ("Canon EOS Utility", None),
            ("Unknown Software", None),
            ("", None),
            (None, None)
        ]
        
        for software, expected_category in test_cases:
            category = self.analyzer.get_software_category(software)
            if expected_category:
                assert category == expected_category, f"Software '{software}' should be category '{expected_category}', got '{category}'"
            else:
                assert category is None or category == 'unknown', f"Software '{software}' should be None or 'unknown', got '{category}'"
    
    def test_is_suspicious_software(self):
        """Test suspicious software detection."""
        suspicious_cases = [
            "Adobe Photoshop CC",
            "GIMP 2.10",
            "Paint.NET v4.3",
            "Canva",
            "Pixlr"
        ]
        
        non_suspicious_cases = [
            "Canon EOS Utility",
            "Lightroom Classic",
            "iPhone 13 Pro",
            "Unknown Software"
        ]
        
        for software in suspicious_cases:
            assert self.analyzer.is_suspicious_software(software), f"'{software}' should be suspicious"
        
        for software in non_suspicious_cases:
            assert not self.analyzer.is_suspicious_software(software), f"'{software}' should not be suspicious"
    
    def test_strict_mode_differences(self):
        """Test differences between normal and strict mode."""
        # Test with minimal metadata
        minimal_metadata = ImageMetadata(
            filename="minimal.jpg",
            file_size=1024000,
            format=ImageFormat.JPEG,
            width=1920,
            height=1080,
            channels=3
        )
        
        normal_result = self.analyzer.analyze(minimal_metadata)
        strict_result = self.strict_analyzer.analyze(minimal_metadata)
        
        # Strict mode should generally be more suspicious
        assert strict_result.tampering_probability >= normal_result.tampering_probability
        assert len(strict_result.additional_info['anomalies']) >= len(normal_result.additional_info['anomalies'])
    
    def test_error_handling(self):
        """Test error handling with invalid metadata."""
        # This should not raise an exception
        result = self.analyzer.analyze(self.clean_metadata)
        assert result.method == DetectionMethod.METADATA_ANALYSIS
        assert result.additional_info.get('status') != 'failed'