"""Contactless fingerprint extraction and matching research prototype.

Milestone M2 implements real classical computer-vision capture QC, finger
segmentation, ruler/ridge-spacing 500 PPI scaling, and Gabor ridge enhancement.
Stage 4 (minutiae extraction & SourceAFIS Java CLI matching) remains a stub
returning ``not_implemented`` until M3.

NOTICE:
- Runs 100% locally. No biometric data is transmitted to external services.
- Liveness detection / anti-spoofing is NOT implemented yet.
- Only consented images (user's own fingers) or properly licensed datasets
  may be used.
"""

__version__ = "0.2.0"
__milestone__ = "M2"
LIVENESS_DETECTION_IMPLEMENTED = False
