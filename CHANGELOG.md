# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-07

### Added
- **Phase 1: TESS Light Curve Stitching & Ingestion**
  - Multi-sector TESS light curve search, download, and stitching via NASA MAST
  - Robust chunked FITS download with resume capability and retry logic
  - Savitzky-Golay detrending preserving transit-shaped features
  - Quality-flag cleaning, NaN/inf removal, and sigma-clipping of outliers
  - TESS momentum dump cadence masking

- **Phase 2: Dual Detection Engine**
  - **Engine 1**: Hand-rolled Box Least Squares (BLS) periodogram (Kovács et al. 2002)
    - Optimal depth/duration estimation for each trial period
    - Top-N peak extraction with SNR and chi² metrics
  - **Engine 2**: Unsupervised anomaly detection
    - Sliding-window robust Z-score (median/MAD)
    - Isolation Forest over (flux, z) features for anomaly scoring
    - Contiguous anomaly clustering into physical event candidates

- **Phase 3: Astrophysical Vetting Pipeline**
  - Odd/Even transit depth test for eclipsing binary flagging
  - Duration-to-period consistency check using stellar density (Seager & Mallen-Ornelas 2003)
  - Transit shape boxiness test (U-shaped planetary vs V-shaped grazing EB)
  - Momentum dump and data gap proximity filter
  - Signal-to-pink-noise ratio (SPNR) for correlated red noise
  - Secondary eclipse check for self-luminous companion detection

- **Phase 4: Catalog Integration & Persistence**
  - TIC v9 catalog queries for stellar parameters
  - Gaia DR3 cross-match for precise astrometry and stellar density
  - ExoFOP-TESS disposition lookup for known false positives/planets
  - SQLite WAL-mode persistence with CandidateDB schema
  - Batch CLI (`anomaly9-batch`) for multi-target processing with config-driven pipelines
  - JSON/CSV export of ranked candidates with vetting reports

### Changed
- Updated Python requirement to 3.10+
- Modernized packaging with `pyproject.toml` (PEP 621)
- Code style enforcement with `ruff` (lint + format)
- GitHub Actions CI matrix testing on Python 3.8–3.12

### Fixed
- Removed temporary development scripts from repository root
- Added local SQLite database files to `.gitignore`
- Resolved all linting issues for clean CI pipeline
