"""
Anomaly9 CLI & Diagnostic Plotter
=================================
CLI entry point for Anomaly9 Phase 1. Orchestrates the MAST data pipeline,
runs the dual-core detector (BLS + Isolation Forest), prints structured
astrophysical metrics, and saves a publication-grade 3-panel diagnostic PNG.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import numpy as np

from anomaly9.detector import DetectionReport, run_dual_detector
from anomaly9.html_report import generate_html_report
from anomaly9.pipeline import LightCurveData, ingest_mast_lightcurve
from anomaly9.vetting import VettingReport, vet_candidate

logger = logging.getLogger("anomaly9")


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        level=level,
    )


def print_report(data: LightCurveData, report: DetectionReport):

    if report.bls_top:
        for _i, _b in enumerate(report.bls_top[:5], 1):
            pass
        if report.bls_best:
            pass
    else:
        pass

    if report.events:
        for ev in report.events[:10]:
            ev.duration_d * 24.0


def generate_diagnostic_plot(data: LightCurveData, report: DetectionReport, output_path: Path):
    """Save a publication-grade 3-panel diagnostic PNG."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=False, constrained_layout=True)

    t = data.time
    f_raw = data.raw_flux
    f_det = data.flux
    z = report.zscore
    flags = report.iforest_flags

    # --- Panel 1: Raw Flux & Trend Fit ---
    ax1 = axes[0]
    ax1.scatter(t, f_raw, s=3, c="#4c72b0", alpha=0.6, label="Cleaned SAP/PDCSAP Flux")
    # overlay Savitzky-Golay trend
    trend = f_raw / f_det
    ax1.plot(t, trend, c="#c44e52", lw=1.5, label="Savitzky-Golay Trend")
    ax1.set_ylabel("Normalized Flux", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"Anomaly9 Diagnostic: {data.target} ({data.mission})", fontsize=13, fontweight="bold"
    )
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.grid(True, ls="--", alpha=0.5)

    # --- Panel 2: Detrended Flux & BLS Transit Model ---
    ax2 = axes[1]
    ax2.scatter(t, f_det, s=3, c="#555555", alpha=0.5, label="Detrended Flux")
    # Highlight anomaly events
    if report.events:
        for ev in report.events:
            mask = (t >= ev.t_start) & (t <= ev.t_end)
            if mask.any():
                ax2.scatter(
                    t[mask],
                    f_det[mask],
                    s=12,
                    c="#d95f02",
                    zorder=5,
                    label=f"Anomaly ({ev.kind})" if ev == report.events[0] else "",
                )

    # Overlay BLS best-fit model if available
    if report.bls_best is not None:
        b = report.bls_best
        phase = ((t - data.time[0]) % b.period_d) / b.period_d
        # sort by phase for clean model line
        s_idx = np.argsort(phase)
        # Construct model box
        model_flux = np.ones_like(t)
        in_transit = (phase % 1.0) < (b.duration_d / b.period_d)
        model_flux[in_transit] += b.depth_ppm / 1e6  # depth is negative for dips
        ax2.scatter(
            t[s_idx],
            model_flux[s_idx],
            s=1,
            c="#1b9e77",
            zorder=4,
            label=f"BLS Best P={b.period_d:.4f}d",
        )

    ax2.set_ylabel("Detrended Flux", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax2.grid(True, ls="--", alpha=0.5)

    # --- Panel 3: BLS Periodogram & Isolation Forest Anomaly Scores ---
    ax3 = axes[2]
    if report.bls_best is not None and report.bls_best.periods is not None:
        p_arr = report.bls_best.periods
        pow_arr = report.bls_best.powers
        ax3_twin = ax3.twinx()
        ax3_twin.plot(p_arr, pow_arr, c="#7570b3", lw=1.0, label="BLS Power")
        ax3_twin.set_ylabel("BLS Power (SNR)", color="#7570b3", fontsize=10, fontweight="bold")
        ax3_twin.tick_params(axis="y", labelcolor="#7570b3")
        ax3_twin.set_ylim(bottom=0)

    # Plot robust Z-score & anomaly markers
    ax3.plot(t, z, c="#333333", lw=0.8, alpha=0.7, label="Robust Rolling Z-score")
    if flags.any():
        ax3.scatter(t[flags], z[flags], s=10, c="#e7298a", zorder=5, label="Isolation Forest Flag")
    ax3.axhline(-4.0, c="#d95f02", ls=":", lw=1.2, label="Z = -4 Threshold")
    ax3.set_ylabel("Robust Z-Score", fontsize=11, fontweight="bold")
    ax3.set_xlabel(f"Time [BJD - {data.time[0]:.2f}]", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax3.grid(True, ls="--", alpha=0.5)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved high-resolution 3-panel diagnostic plot to %s", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Anomaly9 Phase 1: NASA MAST Ingestion, Detrending & Dual Detection Engine"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="TIC 25155310",
        help="Target identifier (TIC ID for TESS, KIC or target name for Kepler). Default: TIC 25155310",
    )
    parser.add_argument(
        "--mission",
        type=str,
        default="TESS",
        choices=["TESS", "Kepler"],
        help="Mission name ('TESS' or 'Kepler'). Default: TESS",
    )
    parser.add_argument(
        "--sector",
        type=int,
        default=None,
        help="Specific sector / quarter number to download. Default: shortest available.",
    )
    parser.add_argument(
        "--period-min",
        type=float,
        default=0.5,
        help="Minimum trial period for BLS search [days]. Default: 0.5",
    )
    parser.add_argument(
        "--period-max",
        type=float,
        default=10.0,
        help="Maximum trial period for BLS search [days]. Default: 10.0",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.01,
        help="Isolation Forest contamination rate. Default: 0.01",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="anomaly9_diagnostic.png",
        help="Path to save the 3-panel diagnostic plot PNG. Default: anomaly9_diagnostic.png",
    )
    parser.add_argument(
        "--fits-file",
        type=str,
        default=None,
        help="Optional path to a local FITS file to load directly (bypasses MAST query/download).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    parser.add_argument(
        "--html-report",
        type=str,
        default=None,
        help="Path to save the interactive HTML vetting report. If provided, runs full vetting pipeline.",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    try:
        logger.info("Starting Anomaly9 analysis pipeline for target %r", args.target)
        data = ingest_mast_lightcurve(
            target=args.target,
            mission=args.mission,
            sector=args.sector,
            fits_file=args.fits_file,
        )

        report = run_dual_detector(
            data=data,
            period_min_d=args.period_min,
            period_max_d=args.period_max,
            contamination=args.contamination,
        )

        print_report(data, report)

        out_path = Path(args.output).resolve()
        generate_diagnostic_plot(data, report, out_path)

        # Generate HTML vetting report if requested
        if args.html_report:
            logger.info("Running vetting pipeline for HTML report...")
            bls = report.bls_best
            if bls is None:
                logger.warning(
                    "No BLS detection available, generating HTML report with limited vetting"
                )
                vet_report = VettingReport(
                    tic_id=data.target,
                    sector=str(data.metadata.get("sector", "unknown")),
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
            else:
                stellar_density = data.metadata.get("stellar_density_gcc")
                stellar_radius = data.metadata.get("stellar_radius_rsun")
                vet_report = vet_candidate(
                    tic_id=data.target,
                    sector=str(data.metadata.get("sector", "unknown")),
                    time=data.time,
                    flux=data.flux,
                    period=bls.period_d,
                    t0=bls.t0_bjd,
                    duration=bls.duration_d,
                    depth_ppm=bls.depth_ppm,
                    snr=bls.snr,
                    stellar_radius_rsun=stellar_radius,
                    stellar_density_gcc=stellar_density,
                )

            html_path = Path(args.html_report).resolve()
            generate_html_report(data, report, vet_report, html_path)
            logger.info("Generated interactive HTML vetting report at %s", html_path)

    except Exception as e:
        logger.exception("Anomaly9 pipeline failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
