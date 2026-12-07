"""
Unit tests for Anomaly9 HTML report generation.
"""

import tempfile
from pathlib import Path

import numpy as np

from anomaly9.detector import AnomalyEvent, BLSResult, DetectionReport
from anomaly9.html_report import generate_html_report
from anomaly9.pipeline import LightCurveData
from anomaly9.vetting import VettingCheckResult, VettingReport


def _make_synthetic_data() -> LightCurveData:
    """Create synthetic light curve data for testing."""
    n = 5000
    time = np.linspace(0, 30, n)
    flux = np.ones(n)
    # Add a transit-like dip
    flux[(time >= 10.0) & (time <= 10.2)] = 0.98
    flux[(time >= 20.0) & (time <= 20.2)] = 0.98
    flux[(time >= 30.0) & (time <= 30.2)] = 0.98

    raw_flux = flux * (1.0 + 0.05 * np.sin(2 * np.pi * time / 10.0))

    return LightCurveData(
        target="TIC 25155310",
        mission="TESS",
        time=time,
        raw_flux=raw_flux,
        flux=flux,
        cadence_s=120.0,
        metadata={
            "target_name": "TIC 25155310",
            "mission": "TESS",
            "sector": "1",
            "teff": "5800",
        },
    )


def _make_detection_report(data: LightCurveData) -> DetectionReport:
    """Create a synthetic detection report for testing."""
    bls_best = BLSResult(
        period_d=1.0940,
        t0_bjd=1325.3617,
        duration_d=0.129,
        depth_ppm=1699.3,
        snr=51.3,
        in_transit_frac=0.1,
        chi2=1.0,
        periods=np.linspace(0.5, 10.0, 1000),
        powers=np.random.rand(1000) * 10,
        depths=np.random.rand(1000) * 1000,
    )
    bls_best.powers[500] = 51.3  # Make the best peak clear

    zscore = np.random.randn(len(data.time)) * 0.5
    zscore[100:120] = -5.0  # Transit dip
    zscore[500:520] = -5.0
    zscore[900:920] = -5.0

    iforest_scores = -np.random.rand(len(data.time))  # Anomaly scores (negative = more anomalous)
    iforest_scores[100:120] = -0.8
    iforest_scores[500:520] = -0.8
    iforest_scores[900:920] = -0.8

    iforest_flags = np.zeros(len(data.time), dtype=bool)
    iforest_flags[100:120] = True
    iforest_flags[500:520] = True
    iforest_flags[900:920] = True

    events = [
        AnomalyEvent(
            t_start=data.time[100],
            t_end=data.time[120],
            t_mid=data.time[110],
            duration_d=0.02,
            depth_ppm=-20000.0,
            kind="dip",
            min_zscore=-5.0,
            n_points=20,
        ),
        AnomalyEvent(
            t_start=data.time[500],
            t_end=data.time[520],
            t_mid=data.time[510],
            duration_d=0.02,
            depth_ppm=-20000.0,
            kind="dip",
            min_zscore=-5.0,
            n_points=20,
        ),
        AnomalyEvent(
            t_start=data.time[900],
            t_end=data.time[920],
            t_mid=data.time[910],
            duration_d=0.02,
            depth_ppm=-20000.0,
            kind="dip",
            min_zscore=-5.0,
            n_points=20,
        ),
    ]

    return DetectionReport(
        bls_best=bls_best,
        bls_top=[bls_best],
        zscore=zscore,
        iforest_scores=iforest_scores,
        iforest_flags=iforest_flags,
        events=events,
    )


def _make_vetting_report() -> VettingReport:
    """Create a synthetic vetting report for testing."""
    check_results = [
        VettingCheckResult(
            name="odd_even_depth",
            passed=True,
            value=0.02,
            threshold=0.15,
            description="Odd/even transit depth consistency check",
        ),
        VettingCheckResult(
            name="duration_period_consistency",
            passed=False,
            value=0.15,
            threshold=0.10,
            description="Transit duration vs period consistency",
        ),
        VettingCheckResult(
            name="transit_shape_boxiness",
            passed=True,
            value=0.8,
            threshold=0.5,
            description="Transit shape boxiness (U-shaped vs V-shaped)",
        ),
        VettingCheckResult(
            name="momentum_dump_proximity",
            passed=False,
            value=0.01,
            threshold=0.05,
            description="Proximity to TESS momentum dump",
        ),
        VettingCheckResult(
            name="signal_to_pink_noise",
            passed=True,
            value=15.0,
            threshold=7.0,
            description="Signal-to-pink-noise ratio",
        ),
        VettingCheckResult(
            name="secondary_eclipse",
            passed=True,
            value=0.0,
            threshold=50.0,
            description="Secondary eclipse depth check",
        ),
    ]

    return VettingReport.from_checks(
        tic_id="TIC 25155310",
        sector="1",
        period=1.0940,
        t0=1325.3617,
        duration=0.129,
        depth_ppm=1699.3,
        snr=51.3,
        check_results=check_results,
    )


def test_generate_html_report():
    """Test HTML report generation."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        # Verify file was created
        assert output_path.exists()
        assert output_path.stat().st_size > 0

        # Verify it's valid HTML
        content = output_path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert "<html" in content
        assert "</html>" in content

        # Verify key content
        assert "TIC 25155310" in content
        assert "Anomaly9 Vetting Report" in content
        assert "FALSE_POSITIVE" in content or "CANDIDATE" in content or "AMBIGUOUS" in content
        assert "Plotly" in content or "plotly" in content

        # Verify JSON data is embedded
        assert "rawData" in content
        assert "detrendedData" in content
        assert "phaseData" in content
        assert "anomalyData" in content
        assert "blsData" in content


def test_generate_html_report_no_bls():
    """Test HTML report generation when no BLS detection."""
    data = _make_synthetic_data()

    # Detection report with no BLS
    det_report = DetectionReport(
        bls_best=None,
        bls_top=[],
        zscore=np.random.randn(len(data.time)) * 0.5,
        iforest_scores=-np.random.rand(len(data.time)),
        iforest_flags=np.zeros(len(data.time), dtype=bool),
        events=[],
    )

    # Vetting report with no BLS
    vet_report = VettingReport(
        tic_id="TIC 25155310",
        sector="1",
        disposition="FALSE_POSITIVE",
        confidence_score=0.0,
        vetting_flags=["NO_BLS_DETECTION"],
        metrics={
            "period_d": 0.0,
            "t0_bjd": 0.0,
            "duration_d": 0.0,
            "depth_ppm": 0.0,
            "snr": 0.0,
        },
        check_details=[],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report_no_bls.html"
        generate_html_report(data, det_report, vet_report, output_path)

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        assert "TIC 25155310" in content
        assert "NO_BLS_DETECTION" in content


def test_html_report_contains_interactive_elements():
    """Test that the HTML report contains interactive Plotly elements."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        content = output_path.read_text(encoding="utf-8")

        # Check for Plotly CDN
        assert "cdn.plot.ly" in content or "plotly" in content.lower()

        # Check for plot containers
        assert 'id="plot-raw"' in content
        assert 'id="plot-detrended"' in content
        assert 'id="plot-phase-folded"' in content
        assert 'id="plot-anomaly-flux"' in content
        assert 'id="plot-anomaly-zscore"' in content
        assert 'id="plot-bls-periodogram"' in content

        # Check for JavaScript plot creation functions
        assert "createRawPlot" in content
        assert "createDetrendedPlot" in content
        assert "createPhaseFoldedPlot" in content
        assert "createAnomalyFluxPlot" in content
        assert "createAnomalyZScorePlot" in content
        assert "createBLSPeriodogramPlot" in content


def test_html_report_dark_mode():
    """Test that the HTML report uses dark mode styling."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        content = output_path.read_text(encoding="utf-8")

        # Check for dark mode colors
        assert "#0B1120" in content  # Deep Midnight Navy background
        assert "#11192C" in content  # Card background
        assert "#17213A" in content  # Elevated background
        assert "#E8EBF0" in content  # Primary text


def test_html_report_vetting_checks():
    """Test that vetting checks are properly rendered."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        content = output_path.read_text(encoding="utf-8")

        # Check for check items
        assert "odd_even_depth" in content.replace("_", " ").title() or "Odd Even Depth" in content
        assert "Duration Period Consistency" in content
        assert "Transit Shape Boxiness" in content
        assert "Momentum Dump Proximity" in content
        assert "Signal To Pink Noise" in content
        assert "Secondary Eclipse" in content

        # Check for pass/fail indicators
        assert "check-status pass" in content
        assert "check-status fail" in content


def test_html_report_metrics():
    """Test that astrophysical metrics are displayed."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        content = output_path.read_text(encoding="utf-8")

        # Check for key metrics
        assert "Orbital Period" in content
        assert "Mid-Transit Time" in content
        assert "Transit Duration" in content
        assert "Transit Depth" in content
        assert "BLS SNR" in content
        assert "Confidence Score" in content

        # Check for values
        assert "1.0940" in content  # Period
        assert "1699.3" in content  # Depth
        assert "51.3" in content  # SNR


def test_html_report_self_contained():
    """Test that the HTML report is self-contained (no external dependencies except Plotly CDN)."""
    data = _make_synthetic_data()
    det_report = _make_detection_report(data)
    vet_report = _make_vetting_report()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "test_report.html"
        generate_html_report(data, det_report, vet_report, output_path)

        content = output_path.read_text(encoding="utf-8")

        # Should not reference local files
        assert "file://" not in content
        assert "../" not in content

        # Should have inline CSS and JS
        assert "<style>" in content
        assert "<script>" in content

        # Should have Plotly CDN
        assert "cdn.plot.ly" in content
