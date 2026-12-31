"""Stage 2: Capture QC, Finger Segmentation, and Alignment (Agent 2 owns)."""

from photo_fp.capture.service import (
    CaptureProcessorService,
    StubCaptureProcessor,
    detect_ruler_scale_auto,
)

__all__ = [
    "CaptureProcessorService",
    "StubCaptureProcessor",
    "detect_ruler_scale_auto",
]
