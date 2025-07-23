"""Detection endpoints for image tampering analysis."""

import logging
import time
import asyncio
from typing import List, Optional
import tempfile
import os

from fastapi import APIRouter, UploadFile, File, Form, Request, HTTPException, status
from fastapi.responses import JSONResponse

from src.models.api import (
    DetectionRequest, DetectionResponse, BatchDetectionRequest, 
    BatchDetectionResponse, FileUploadInfo
)
from ..exceptions import FileProcessingException, ModelException, DetectionException
from .monitoring import update_processing_stats
from src.utils.image_loader import ImageLoader
from src.processing.preprocessor import PreProcessor
from src.models.image import DetectionMethod

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/", response_model=DetectionResponse)
async def detect_tampering(
    request: Request,
    image: UploadFile = File(..., description="Image file to analyze"),
    methods: Optional[str] = Form(None, description="Comma-separated list of detection methods"),
    confidence_threshold: Optional[float] = Form(0.5, description="Confidence threshold (0.0-1.0)"),
    include_regions: bool = Form(True, description="Include detected regions in response"),
    include_method_details: bool = Form(True, description="Include individual method scores")
):
    """
    Detect tampering in a single image.
    
    Upload an image file and receive tampering detection results including:
    - Overall tampering classification (valid/tampered)
    - Confidence score (0-100)
    - Individual detection method results
    - Detected tampering regions (if any)
    """
    start_time = time.time()
    temp_file_path = None
    
    try:
        # Validate file upload
        try:
            file_info = await validate_file_upload(image)
            logger.info(f"Processing image: {file_info.filename} ({file_info.file_size} bytes)")
        except Exception as e:
            if "validation error" in str(e).lower() or "not allowed" in str(e).lower() or "exceeds maximum" in str(e).lower():
                raise FileProcessingException(str(e))
            raise
        
        # Parse detection methods
        selected_methods = parse_detection_methods(methods)
        
        # Create detection request
        try:
            detection_request = DetectionRequest(
                methods=selected_methods,
                confidence_threshold=confidence_threshold,
                include_regions=include_regions,
                include_method_details=include_method_details
            )
        except Exception as e:
            if "validation error" in str(e).lower() or "Input should be" in str(e):
                raise FileProcessingException(f"Invalid request parameters: {str(e)}")
            raise
        
        # Save uploaded file temporarily
        temp_file_path = await save_uploaded_file(image)
        
        # Process the image
        result = await process_single_image(
            request, temp_file_path, detection_request
        )
        
        # Update statistics
        processing_time = time.time() - start_time
        update_processing_stats(
            success=True,
            processing_time=processing_time,
            is_tampered=result.result.is_tampered if result.result else None,
            methods_used=[m.value for m in (selected_methods or [])]
        )
        
        return result
        
    except Exception as e:
        # Update error statistics
        processing_time = time.time() - start_time
        update_processing_stats(success=False, processing_time=processing_time)
        
        logger.error(f"Detection failed: {str(e)}")
        
        if isinstance(e, (FileProcessingException, ModelException, DetectionException)):
            raise e
        else:
            raise DetectionException(f"Detection processing failed: {str(e)}")
    
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to clean up temp file {temp_file_path}: {str(e)}")


@router.post("/batch", response_model=BatchDetectionResponse)
async def detect_tampering_batch(
    request: Request,
    images: List[UploadFile] = File(..., description="List of image files to analyze"),
    methods: Optional[str] = Form(None, description="Comma-separated list of detection methods"),
    confidence_threshold: Optional[float] = Form(0.5, description="Confidence threshold (0.0-1.0)"),
    include_regions: bool = Form(True, description="Include detected regions in response"),
    include_method_details: bool = Form(True, description="Include individual method scores"),
    max_concurrent: int = Form(5, description="Maximum concurrent processing (1-20)"),
    fail_fast: bool = Form(False, description="Stop processing on first error")
):
    """
    Detect tampering in multiple images (batch processing).
    
    Upload multiple image files and receive tampering detection results for each.
    Processing is done concurrently for improved performance.
    """
    start_time = time.time()
    
    try:
        # Validate batch request
        if len(images) == 0:
            raise FileProcessingException("No images provided for batch processing")
        
        if len(images) > 50:  # Reasonable limit
            raise FileProcessingException("Too many images. Maximum 50 images per batch")
        
        # Parse detection methods
        selected_methods = parse_detection_methods(methods)
        
        # Create batch detection request
        batch_request = BatchDetectionRequest(
            methods=selected_methods,
            confidence_threshold=confidence_threshold,
            include_regions=include_regions,
            include_method_details=include_method_details,
            max_concurrent=min(max(max_concurrent, 1), 20),  # Clamp between 1-20
            fail_fast=fail_fast
        )
        
        # Process images in batches
        results = await process_batch_images(request, images, batch_request)
        
        # Calculate statistics
        total_processing_time = time.time() - start_time
        processed_count = len([r for r in results if r.success])
        failed_count = len([r for r in results if not r.success])
        avg_processing_time = total_processing_time / len(results) if results else 0
        
        # Update global statistics
        for result in results:
            update_processing_stats(
                success=result.success,
                processing_time=result.processing_info.get('processing_time', 0),
                is_tampered=result.result.is_tampered if result.result else None,
                methods_used=[m.value for m in (selected_methods or [])]
            )
        
        # Create batch response
        batch_response = BatchDetectionResponse(
            success=failed_count == 0,
            total_images=len(images),
            processed_images=processed_count,
            failed_images=failed_count,
            results=results,
            errors=[
                {"image_index": i, "error": r.error}
                for i, r in enumerate(results) if not r.success
            ],
            total_processing_time=total_processing_time,
            average_processing_time=avg_processing_time
        )
        
        logger.info(
            f"Batch processing completed: {processed_count}/{len(images)} successful, "
            f"total time: {total_processing_time:.2f}s"
        )
        
        return batch_response
        
    except Exception as e:
        logger.error(f"Batch detection failed: {str(e)}")
        
        if isinstance(e, (FileProcessingException, ModelException, DetectionException)):
            raise e
        else:
            raise DetectionException(f"Batch processing failed: {str(e)}")


@router.post("/kyc", response_model=DetectionResponse)
async def detect_tampering_kyc(
    request: Request,
    image: UploadFile = File(..., description="Image file to analyze for KYC"),
    confidence_threshold: Optional[float] = Form(0.8, description="Confidence threshold (0.0-1.0)")
):
    """
    Fast tampering detection optimized for KYC workflows.
    
    This endpoint is optimized for speed and uses only the fastest detection methods:
    - Error Level Analysis (ELA) - Fast JPEG compression analysis
    - Metadata Analysis - Quick EXIF data validation
    
    Returns minimal response for fast processing (<2 seconds target).
    """
    start_time = time.time()
    temp_file_path = None
    
    try:
        # Validate file upload
        file_info = await validate_file_upload(image)
        logger.info(f"KYC processing image: {file_info.filename} ({file_info.file_size} bytes)")
        
        # Save uploaded file temporarily
        temp_file_path = await save_uploaded_file(image)
        
        # Create KYC-optimized detection request
        detection_request = DetectionRequest(
            methods=[
                DetectionMethod.ERROR_LEVEL_ANALYSIS,  # Fast JPEG analysis
                DetectionMethod.METADATA_ANALYSIS     # Quick EXIF check
            ],
            confidence_threshold=confidence_threshold,
            include_regions=False,        # Skip region analysis for speed
            include_method_details=False  # Minimal response
        )
        
        # Process with KYC optimizations
        result = await process_single_image_kyc(
            request, temp_file_path, detection_request
        )
        
        # Update statistics
        processing_time = time.time() - start_time
        update_processing_stats(
            success=True,
            processing_time=processing_time,
            is_tampered=result.result.is_tampered if result.result else None,
            methods_used=["error_level_analysis", "metadata_analysis"]
        )
        
        return result
        
    except Exception as e:
        # Update error statistics
        processing_time = time.time() - start_time
        update_processing_stats(success=False, processing_time=processing_time)
        
        logger.error(f"KYC detection failed: {str(e)}")
        
        if isinstance(e, (FileProcessingException, ModelException, DetectionException)):
            raise e
        else:
            raise DetectionException(f"KYC detection processing failed: {str(e)}")
    
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to clean up temp file {temp_file_path}: {str(e)}")


async def validate_file_upload(file: UploadFile) -> FileUploadInfo:
    """Validate uploaded file."""
    try:
        # Check file size
        content = await file.read()
        file_size = len(content)
        
        # Reset file pointer
        await file.seek(0)
        
        # Basic validation before creating FileUploadInfo
        if file_size == 0:
            raise FileProcessingException("Empty file not allowed")
        
        # Create file info for validation
        file_info = FileUploadInfo(
            filename=file.filename or "unknown",
            content_type=file.content_type or "unknown",
            file_size=file_size
        )
        
        return file_info
        
    except Exception as e:
        if isinstance(e, FileProcessingException):
            raise
        # Convert validation errors to FileProcessingException for proper HTTP status
        raise FileProcessingException(f"File validation failed: {str(e)}")


def parse_detection_methods(methods_str: Optional[str]) -> Optional[List[DetectionMethod]]:
    """Parse detection methods from string."""
    if not methods_str:
        return None
    
    try:
        method_names = [name.strip().lower() for name in methods_str.split(",")]
        
        # Map string names to DetectionMethod enum values
        method_mapping = {
            'error_level_analysis': DetectionMethod.ERROR_LEVEL_ANALYSIS,
            'metadata_analysis': DetectionMethod.METADATA_ANALYSIS,
            'statistical_analysis': DetectionMethod.STATISTICAL_ANALYSIS,
            'copy_move_detection': DetectionMethod.COPY_MOVE_DETECTION,
            'prnu_analysis': DetectionMethod.PRNU_ANALYSIS,
            'wavelet_analysis': DetectionMethod.WAVELET_ANALYSIS,
            'resampling_detection': DetectionMethod.RESAMPLING_DETECTION,
            'jpeg_ghost_detection': DetectionMethod.JPEG_GHOST_DETECTION,
            'lighting_analysis': DetectionMethod.LIGHTING_ANALYSIS,
            'cfa_analysis': DetectionMethod.CFA_ANALYSIS,
            'cnn_classifier': DetectionMethod.CNN_CLASSIFIER,
            'traditional_ml': DetectionMethod.TRADITIONAL_ML,
            'ensemble': DetectionMethod.ENSEMBLE
        }
        
        parsed_methods = []
        for name in method_names:
            if name in method_mapping:
                parsed_methods.append(method_mapping[name])
            elif name:  # Only raise error for non-empty invalid names
                raise ValueError(f"Unknown detection method: {name}")
        
        return parsed_methods if parsed_methods else None
        
    except ValueError as e:
        raise FileProcessingException(f"Invalid detection method: {str(e)}")


async def save_uploaded_file(file: UploadFile) -> str:
    """Save uploaded file to temporary location."""
    try:
        # Create temporary file
        suffix = os.path.splitext(file.filename or "")[1] or ".jpg"
        temp_fd, temp_path = tempfile.mkstemp(suffix=suffix)
        
        # Write file content
        content = await file.read()
        with os.fdopen(temp_fd, 'wb') as temp_file:
            temp_file.write(content)
        
        return temp_path
        
    except Exception as e:
        raise FileProcessingException(f"Failed to save uploaded file: {str(e)}")


async def process_single_image(
    request: Request,
    image_path: str,
    detection_request: DetectionRequest
) -> DetectionResponse:
    """Process a single image for tampering detection."""
    start_time = time.time()
    
    try:
        # Get processing components from app state
        feature_extractor = getattr(request.app.state, 'feature_extractor', None)
        result_aggregator = getattr(request.app.state, 'result_aggregator', None)
        
        if not feature_extractor:
            raise ModelException("Feature extractor not available", "feature_extractor")
        
        if not result_aggregator:
            raise ModelException("Result aggregator not available", "result_aggregator")
        
        # Load and preprocess image
        preprocessor = PreProcessor()
        
        # Load and preprocess image in one step
        processed_image = preprocessor.process_from_file(image_path)
        
        # Convert detection methods from DetectionMethod enum to string list for feature extractor
        selected_engines = None
        if detection_request.methods:
            # Map DetectionMethod enum values to engine names
            method_to_engine = {
                DetectionMethod.ERROR_LEVEL_ANALYSIS: 'ela',
                DetectionMethod.METADATA_ANALYSIS: 'metadata',
                DetectionMethod.STATISTICAL_ANALYSIS: 'statistical',
                DetectionMethod.COPY_MOVE_DETECTION: 'copy_move',
                DetectionMethod.PRNU_ANALYSIS: 'prnu',
                DetectionMethod.WAVELET_ANALYSIS: 'wavelet',
                DetectionMethod.RESAMPLING_DETECTION: 'resampling',
                DetectionMethod.JPEG_GHOST_DETECTION: 'jpeg_ghost',
                DetectionMethod.LIGHTING_ANALYSIS: 'lighting',
                DetectionMethod.CFA_ANALYSIS: 'cfa'
            }
            selected_engines = [
                method_to_engine.get(method)
                for method in detection_request.methods
                if method_to_engine.get(method)
            ]
        
        # Extract features using selected methods
        detection_scores = await asyncio.to_thread(
            feature_extractor.extract_features,
            processed_image,
            selected_engines=selected_engines
        )
        
        # Aggregate results
        detection_result = await asyncio.to_thread(
            result_aggregator.aggregate_results,
            detection_scores,
            image_id=os.path.basename(image_path)
        )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create response
        response = DetectionResponse(
            success=True,
            result=detection_result,
            processing_info={
                "processing_time": processing_time,
                "methods_used": [m.value for m in (detection_request.methods or [])],
                "image_size": f"{processed_image.metadata.width}x{processed_image.metadata.height}",
                "file_size": os.path.getsize(image_path)
            }
        )
        
        logger.info(
            f"Image processed successfully: tampered={detection_result.is_tampered}, "
            f"confidence={detection_result.overall_confidence:.3f}, time={processing_time:.2f}s"
        )
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Image processing failed: {str(e)}")
        
        return DetectionResponse(
            success=False,
            error=str(e),
            processing_info={"processing_time": processing_time}
        )


async def process_single_image_kyc(
    request: Request,
    image_path: str,
    detection_request: DetectionRequest
) -> DetectionResponse:
    """Process a single image with KYC optimizations for speed."""
    start_time = time.time()
    
    try:
        # Get processing components from app state
        feature_extractor = getattr(request.app.state, 'feature_extractor', None)
        result_aggregator = getattr(request.app.state, 'result_aggregator', None)
        
        if not feature_extractor:
            raise ModelException("Feature extractor not available", "feature_extractor")
        
        if not result_aggregator:
            raise ModelException("Result aggregator not available", "result_aggregator")
        
        # KYC-optimized preprocessing
        preprocessor = PreProcessor()
        
        # Load and preprocess image with size limits for speed
        processed_image = preprocessor.process_from_file(image_path)
        
        # Resize large images for faster processing (KYC optimization)
        import cv2
        if processed_image.image_array is not None:
            h, w = processed_image.image_array.shape[:2]
            max_dim = max(h, w)
            
            if max_dim > 800:  # Resize if larger than 800px
                scale = 800 / max_dim
                new_h, new_w = int(h * scale), int(w * scale)
                processed_image.image_array = cv2.resize(
                    processed_image.image_array, 
                    (new_w, new_h), 
                    interpolation=cv2.INTER_AREA
                )
        
        # Extract features using only fast methods
        detection_scores = await asyncio.to_thread(
            feature_extractor.extract_features,
            processed_image,
            selected_engines=['ela', 'metadata']  # Only fast engines
        )
        
        # Aggregate results with minimal processing
        detection_result = await asyncio.to_thread(
            result_aggregator.aggregate_results,
            detection_scores,
            image_id=os.path.basename(image_path)
        )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create minimal response for KYC
        response = DetectionResponse(
            success=True,
            result=detection_result,
            processing_info={
                "processing_time": processing_time,
                "kyc_optimized": True,
                "methods_used": ["error_level_analysis", "metadata_analysis"],
                "file_size": os.path.getsize(image_path)
            }
        )
        
        logger.info(
            f"KYC image processed: tampered={detection_result.is_tampered}, "
            f"confidence={detection_result.overall_confidence:.3f}, time={processing_time:.2f}s"
        )
        
        return response
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"KYC image processing failed: {str(e)}")
        
        return DetectionResponse(
            success=False,
            error=str(e),
            processing_info={"processing_time": processing_time, "kyc_optimized": True}
        )


async def process_batch_images(
    request: Request,
    images: List[UploadFile],
    batch_request: BatchDetectionRequest
) -> List[DetectionResponse]:
    """Process multiple images concurrently."""
    
    # Create semaphore to limit concurrent processing
    semaphore = asyncio.Semaphore(batch_request.max_concurrent)
    
    async def process_single_with_semaphore(image: UploadFile, index: int) -> DetectionResponse:
        """Process single image with concurrency control."""
        async with semaphore:
            temp_file_path = None
            try:
                # Validate and save file
                await validate_file_upload(image)
                temp_file_path = await save_uploaded_file(image)
                
                # Create detection request
                detection_request = DetectionRequest(
                    methods=batch_request.methods,
                    confidence_threshold=batch_request.confidence_threshold,
                    include_regions=batch_request.include_regions,
                    include_method_details=batch_request.include_method_details
                )
                
                # Process image
                result = await process_single_image(request, temp_file_path, detection_request)
                result.processing_info["batch_index"] = index
                
                return result
                
            except Exception as e:
                logger.error(f"Failed to process image {index}: {str(e)}")
                return DetectionResponse(
                    success=False,
                    error=str(e),
                    processing_info={"batch_index": index}
                )
            
            finally:
                # Clean up temporary file
                if temp_file_path and os.path.exists(temp_file_path):
                    try:
                        os.unlink(temp_file_path)
                    except Exception as e:
                        logger.warning(f"Failed to clean up temp file: {str(e)}")
    
    # Process all images concurrently
    tasks = [
        process_single_with_semaphore(image, i)
        for i, image in enumerate(images)
    ]
    
    if batch_request.fail_fast:
        # Process with fail-fast behavior
        results = []
        for task in asyncio.as_completed(tasks):
            result = await task
            results.append(result)
            if not result.success:
                # Cancel remaining tasks
                for remaining_task in tasks:
                    if not remaining_task.done():
                        remaining_task.cancel()
                break
        
        # Sort results by batch index
        results.sort(key=lambda x: x.processing_info.get("batch_index", 0))
    else:
        # Process all images regardless of failures
        results = await asyncio.gather(*tasks, return_exceptions=False)
    
    return results