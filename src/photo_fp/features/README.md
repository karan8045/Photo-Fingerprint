# Stage 4: Features & Matching (`photo_fp.features`)

Owned by **Agent 4**.

## Current Status (M1/M2 Stub)

Real minutiae extraction and biometric matching are **not implemented yet**:

- `StubFeatureExtractor` is an M1/M2 contract stub (`is_stub=True`, `extraction_backend="stub_no_real_minutiae"`). It emits deterministic placeholder minutiae derived from the image hash solely to exercise encrypted storage, API, and UI contracts.
- `StubTemplateMatcher` is an M1/M2 stub (`is_stub=True`, `matcher_backend="stub_matcher_not_implemented"`). It **never** returns `"match"`, `"no_match"`, or `"inconclusive"`; `compare(...)` always returns `MatchDecision.NOT_IMPLEMENTED` (`"not_implemented"`), `score=0.0`, `normalized_score=0.0`, `matched_pairs=0`.

## M3 Implementation Plan

### 1. First Matcher: SourceAFIS (Java)
- Library: **SourceAFIS** (official Java library, Apache-2.0 license).
- Integration: Small local Java CLI wrapper invoked as a subprocess by Python — **no external network calls at runtime**.
- Artifact management: Pin and verify the local JAR checksum before use. Check Java compatibility and license details before downloading any JAR in M3.
- Runtime note: Java `26.0.1` is installed on this machine (`java version "26.0.1"`).

### 2. Candidate Comparison Matcher (Later): NIST NBIS
- Tools: **NIST NBIS** (`mindtct` for minutiae extraction, `bozorth3` for matching, `nfiq` for quality scoring — public domain).
- Planned as a secondary baseline for comparative evaluation once SourceAFIS is wired and benchmarked.

### 3. Expected Input Contract
- 500 PPI grayscale `uint8` ridge image (`EnhancementResult.scaled_500ppi_gray`).
- Horizontally mirrored contactless-to-contact orientation (`mirrored=True`).
- Polarity normalized to **dark ridges on a bright background**.
- Quality rejection enforced **before** matching (`is_acceptable=False` short-circuits with explicit `QualityRejectionReason` codes; no ridges or match scores fabricated).
