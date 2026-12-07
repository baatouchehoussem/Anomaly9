"""
Anomaly9 Batch CLI & Multi-Target Pipeline
===========================================
Command-line interface for running the full Anomaly9 pipeline on multiple targets
with vetting, ranking, and diagnostic output.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anomaly9.catalog import get_stellar_density, get_stellar_radius, is_known_fp
from anomaly9.config import generate_default_toml, load_config
from anomaly9.detector import DetectionReport, run_dual_detector
from anomaly9.pipeline import (
    LightCurveData,
    ingest_mast_lightcurve,
    ingest_mast_lightcurve_multi_sector,
    normalize_target_id,
    run_batch_pipeline,
    sanitize_filename,
)
from anomaly9.storage import CandidateDB
from anomaly9.vetting import VettingReport, vet_candidate

logger = logging.getLogger("anomaly9.cli")


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        level=level,
    )


def parse_catalog(catalog_path: Path, mission: str = "TESS") -> list[str]:
    """Parse a catalog file (newline-separated or CSV with 'tic_id' column).

    Opens with utf-8-sig to handle UTF-8 BOM from Windows PowerShell.
    Applies normalize_target_id to each parsed entry.
    """
    tic_ids = []
    # Use utf-8-sig to automatically strip BOM
    with open(catalog_path, encoding="utf-8-sig") as f:
        content = f.read().strip()
        if not content:
            return tic_ids

        lines = content.splitlines()
        # Check if first line looks like a CSV header
        first_line = lines[0].strip().lower()
        # Known header patterns (exact matches or with commas)
        known_headers = {"tic_id", "target", "id", "tic", "kic"}
        # It's a header if:
        # 1. First line contains comma/tab (multi-column CSV)
        # 2. First line exactly matches a known header name
        # 3. First line starts with known header followed by comma
        has_delimiter = "," in lines[0] or "\t" in lines[0]
        exact_header_match = first_line in known_headers
        starts_with_header = any(first_line.startswith(h + ",") for h in known_headers)
        is_csv_header = has_delimiter or exact_header_match or starts_with_header

        if is_csv_header:
            # CSV with header
            import io

            reader = csv.DictReader(io.StringIO(content))
            for row in reader:
                for key in row:
                    if "tic" in key.lower() or "id" in key.lower() or "target" in key.lower():
                        val = row[key].strip()
                        if val:
                            tic_ids.append(normalize_target_id(val, mission))
                        break
        else:
            # Newline-separated
            for line in lines:
                val = line.strip()
                if val and not val.startswith("#"):
                    tic_ids.append(normalize_target_id(val, mission))
    return tic_ids


def process_single_target(
    tic_id: str,
    mission: str,
    sectors: list[int] | None,
    period_min: float,
    period_max: float,
    period_step: float,
    contamination: float,
    z_window: int,
    bls_top_n: int,
    output_dir: Path,
    diagnostic_dir: Path,
    cache_dir: Path,
    rate_limit_delay: float = 1.0,
    enable_gaia: bool = True,
    enable_tic: bool = True,
    enable_exofop: bool = True,
    skip_known_fp: bool = False,
) -> VettingReport | None:
    """
    Process a single target through the full pipeline.
    Returns VettingReport or None on failure.
    """
    try:
        logger.info("Processing %s (mission=%s)", tic_id, mission)

        # Use multi-sector ingestion if no specific sectors requested
        if sectors is None:
            try:
                data = ingest_mast_lightcurve_multi_sector(
                    target=tic_id,
                    mission=mission,
                    sectors=None,
                    max_sectors=6,
                    window_savgol=120,
                    poly_order=3,
                    sigma_clip=6.0,
                    mask_momentum=True,
                    enable_gaia=enable_gaia,
                    enable_tic=enable_tic,
                    enable_exofop=enable_exofop,
                )
            except Exception as e:
                logger.error("Multi-sector ingestion failed for %s: %s", tic_id, e)
                return None
        else:
            # Try each sector if specified
            data: LightCurveData | None = None
            last_error = None

            for sector in sectors:
                try:
                    data = ingest_mast_lightcurve(
                        target=tic_id,
                        mission=mission,
                        sector=sector,
                        window_savgol=120,
                        poly_order=3,
                        sigma_clip=6.0,
                        enable_gaia=enable_gaia,
                        enable_tic=enable_tic,
                        enable_exofop=enable_exofop,
                    )
                    if data.n_points > 30:
                        break
                except Exception as e:
                    last_error = e
                    logger.warning("Failed to ingest %s sector %s: %s", tic_id, sector, e)
                    continue

            if data is None or data.n_points < 30:
                logger.error("No valid light curve for %s: %s", tic_id, last_error)
                return None

        # Check if target is a known false positive and skip if requested
        if skip_known_fp and is_known_fp(data):
            logger.info("Skipping %s: known false positive per ExoFOP", tic_id)
            return None

        # Run dual detector
        report = run_dual_detector(
            data=data,
            period_min_d=period_min,
            period_max_d=period_max,
            period_step_d=period_step,
            contamination=contamination,
            z_window=z_window,
            bls_top_n=bls_top_n,
        )

        if report.bls_best is None:
            logger.warning("No BLS detection for %s", tic_id)
            # Still create a report with null values
            return VettingReport(
                tic_id=tic_id,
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

        # Run vetting on best BLS candidate
        bls = report.bls_best
        sector_str = str(data.metadata.get("sector", "unknown"))

        # Get stellar density from catalog enrichment
        stellar_density = get_stellar_density(data)

        vetting_report = vet_candidate(
            tic_id=tic_id,
            sector=sector_str,
            time=data.time,
            flux=data.flux,
            period=bls.period_d,
            t0=bls.t0_bjd,
            duration=bls.duration_d,
            depth_ppm=bls.depth_ppm,
            snr=bls.snr,
            stellar_radius_rsun=get_stellar_radius(data),
            stellar_density_gcc=stellar_density,
        )

        # Generate diagnostic plot
        if diagnostic_dir:
            safe_tic_id = sanitize_filename(tic_id)
            try:
                generate_diagnostic_plot(
                    data, report, vetting_report, diagnostic_dir / f"{safe_tic_id}_diagnostic.png"
                )
            except MemoryError:
                logger.warning("MemoryError generating diagnostic plot for %s, skipping", tic_id)
            except Exception as e:
                logger.warning("Failed to generate diagnostic plot for %s: %s", tic_id, e)

        # Rate limiting
        if rate_limit_delay > 0:
            time.sleep(rate_limit_delay)

        return vetting_report

    except Exception as e:
        logger.exception("Error processing %s: %s", tic_id, e)
        return None


def generate_diagnostic_plot(
    data: LightCurveData,
    det_report: DetectionReport,
    vet_report: VettingReport,
    output_path: Path,
):
    """Generate a 5-panel diagnostic plot including vetting results and phase-folded transit."""
    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=False, constrained_layout=True)

    t = data.time
    f_raw = data.raw_flux
    f_det = data.flux
    z = det_report.zscore
    flags = det_report.iforest_flags

    # Panel 1: Raw Flux & Trend
    ax1 = axes[0]
    ax1.scatter(t, f_raw, s=3, c="#4c72b0", alpha=0.6, label="Cleaned Flux")
    trend = f_raw / f_det
    ax1.plot(t, trend, c="#c44e52", lw=1.5, label="Savitzky-Golay Trend")
    ax1.set_ylabel("Normalized Flux", fontsize=11, fontweight="bold")
    title = f"Anomaly9 Phase 2: {data.target} ({data.mission}) | "
    title += (
        f"Disposition: {vet_report.disposition} | Confidence: {vet_report.confidence_score:.2f}"
    )
    ax1.set_title(title, fontsize=13, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.grid(True, ls="--", alpha=0.5)

    # Panel 2: Detrended Flux, BLS Model, Anomalies
    ax2 = axes[1]
    ax2.scatter(t, f_det, s=3, c="#555555", alpha=0.5, label="Detrended Flux")

    # Highlight anomaly events
    if det_report.events:
        for ev in det_report.events:
            mask = (t >= ev.t_start) & (t <= ev.t_end)
            if mask.any():
                ax2.scatter(
                    t[mask],
                    f_det[mask],
                    s=12,
                    c="#d95f02",
                    zorder=5,
                    label=f"Anomaly ({ev.kind})" if ev == det_report.events[0] else "",
                )

    # BLS best-fit model
    if det_report.bls_best is not None:
        b = det_report.bls_best
        phase = ((t - data.time[0]) % b.period_d) / b.period_d
        s_idx = np.argsort(phase)
        model_flux = np.ones_like(t)
        in_transit = (phase % 1.0) < (b.duration_d / b.period_d)
        model_flux[in_transit] += b.depth_ppm / 1e6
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

    # Panel 3: BLS Periodogram & Z-score
    ax3 = axes[2]
    if det_report.bls_best is not None and det_report.bls_best.periods is not None:
        p_arr = det_report.bls_best.periods
        pow_arr = det_report.bls_best.powers
        ax3_twin = ax3.twinx()
        ax3_twin.plot(p_arr, pow_arr, c="#7570b3", lw=1.0, label="BLS Power")
        ax3_twin.set_ylabel("BLS Power (SNR)", color="#7570b3", fontsize=10, fontweight="bold")
        ax3_twin.tick_params(axis="y", labelcolor="#7570b3")
        ax3_twin.set_ylim(bottom=0)

    ax3.plot(t, z, c="#333333", lw=0.8, alpha=0.7, label="Robust Rolling Z-score")
    if flags.any():
        ax3.scatter(t[flags], z[flags], s=10, c="#e7298a", zorder=5, label="Isolation Forest Flag")
    ax3.axhline(-4.0, c="#d95f02", ls=":", lw=1.2, label="Z = -4 Threshold")
    ax3.set_ylabel("Robust Z-Score", fontsize=11, fontweight="bold")
    ax3.set_xlabel(f"Time [BJD - {data.time[0]:.2f}]", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax3.grid(True, ls="--", alpha=0.5)

    # Panel 4: Vetting Check Results
    ax4 = axes[3]
    if vet_report.check_details:
        check_names = [c["name"] for c in vet_report.check_details]
        check_passed = [c["passed"] for c in vet_report.check_details]
        check_values = [c["value"] for c in vet_report.check_details]
        check_thresholds = [c["threshold"] for c in vet_report.check_details]

        y_pos = np.arange(len(check_names))
        colors = ["#1b9e77" if p else "#e7298a" for p in check_passed]
        ax4.barh(y_pos, check_values, color=colors, alpha=0.7, edgecolor="black", height=0.6)

        # Add threshold markers
        for i, (_val, thresh) in enumerate(zip(check_values, check_thresholds, strict=False)):
            if thresh > 0:
                ax4.axvline(
                    thresh,
                    ymin=(i - 0.3) / len(check_names),
                    ymax=(i + 0.3) / len(check_names),
                    color="red",
                    ls="--",
                    lw=1.5,
                    alpha=0.8,
                )

        ax4.set_yticks(y_pos)
        ax4.set_yticklabels([n.replace("_", " ").title() for n in check_names], fontsize=10)
        ax4.set_xlabel("Metric Value", fontsize=11, fontweight="bold")
        ax4.set_title(
            "Vetting Check Results (green=pass, red=fail, dashed=threshold)",
            fontsize=11,
            fontweight="bold",
        )
        ax4.grid(True, ls="--", alpha=0.5, axis="x")

        # Add legend
        from matplotlib.patches import Patch

        legend_elements = [
            Patch(facecolor="#1b9e77", edgecolor="black", label="Pass"),
            Patch(facecolor="#e7298a", edgecolor="black", label="Fail"),
            plt.Line2D([0], [0], color="red", ls="--", lw=1.5, label="Threshold"),
        ]
        ax4.legend(
            handles=legend_elements,
            loc="lower right",
            frameon=True,
            facecolor="white",
            framealpha=0.9,
        )

    # Panel 5: Phase-Folded Transit Light Curve
    ax5 = axes[4]
    if det_report.bls_best is not None:
        b = det_report.bls_best
        phase = ((data.time - b.t0_bjd) % b.period_d) / b.period_d
        # Center phase on 0.0 (transit center)
        phase = (phase + 0.5) % 1.0 - 0.5

        # Sort by phase
        sort_idx = np.argsort(phase)
        phase_sorted = phase[sort_idx]
        flux_sorted = data.flux[sort_idx]

        # Plot detrended flux
        ax5.scatter(phase_sorted, flux_sorted, s=5, c="#555555", alpha=0.5, label="Detrended Flux")

        # Overplot binned version for clarity
        if len(phase_sorted) > 50:
            n_bins = min(100, len(phase_sorted) // 10)
            bin_edges = np.linspace(-0.5, 0.5, n_bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            bin_means = np.zeros(n_bins)
            bin_stds = np.zeros(n_bins)
            for i in range(n_bins):
                mask = (phase_sorted >= bin_edges[i]) & (phase_sorted < bin_edges[i + 1])
                if mask.sum() > 0:
                    bin_means[i] = np.median(flux_sorted[mask])
                    bin_stds[i] = np.std(flux_sorted[mask])
                else:
                    bin_means[i] = np.nan
                    bin_stds[i] = np.nan
            ax5.errorbar(
                bin_centers,
                bin_means,
                yerr=bin_stds,
                fmt="o",
                c="#1b9e77",
                markersize=3,
                capsize=2,
                label="Binned",
                zorder=5,
            )

        # Overplot BLS best-fit model
        in_transit_model = np.abs(bin_centers) < (b.duration_d / b.period_d / 2)
        model_flux = np.ones_like(bin_centers)
        model_flux[in_transit_model] -= b.depth_ppm / 1e6
        ax5.plot(
            bin_centers,
            model_flux,
            c="#c44e52",
            lw=2,
            label=f"BLS Model (P={b.period_d:.4f}d)",
            zorder=6,
        )

        ax5.axvline(0, c="#d95f02", ls=":", lw=1.2, label="Transit Center")
        ax5.set_xlim(-0.15, 0.15)  # Focus on transit region
        ax5.set_xlabel("Phase (days from transit center)", fontsize=11, fontweight="bold")
        ax5.set_ylabel("Normalized Flux", fontsize=11, fontweight="bold")
        ax5.set_title(
            f"Phase-Folded Transit: {data.target} (P={b.period_d:.4f}d)",
            fontsize=12,
            fontweight="bold",
        )
        ax5.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
        ax5.grid(True, ls="--", alpha=0.5)
    else:
        ax5.text(
            0.5,
            0.5,
            "No BLS detection available",
            ha="center",
            va="center",
            transform=ax5.transAxes,
            fontsize=14,
            color="gray",
        )
        ax5.set_title("Phase-Folded Transit: No BLS Detection", fontsize=12, fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved diagnostic plot to %s", output_path)


def write_outputs(reports: list[VettingReport], output_dir: Path):
    """Write ranked results to JSON and CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sort by confidence descending
    sorted_reports = sorted(reports, key=lambda r: r.confidence_score, reverse=True)

    # JSON output
    json_path = output_dir / "candidates_ranked.json"
    json_data = [r.to_dict() for r in sorted_reports]
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    logger.info("Wrote JSON results to %s", json_path)

    # CSV output
    csv_path = output_dir / "candidates_ranked.csv"
    if sorted_reports:
        # Flatten for CSV
        fieldnames = [
            "rank",
            "tic_id",
            "sector",
            "disposition",
            "confidence_score",
            "period_d",
            "t0_bjd",
            "duration_d",
            "depth_ppm",
            "snr",
            "vetting_flags",
        ]
        # Add all possible metric keys
        all_metric_keys = set()
        for r in sorted_reports:
            all_metric_keys.update(r.metrics.keys())
        for k in sorted(all_metric_keys):
            if k not in fieldnames:
                fieldnames.append(k)

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, r in enumerate(sorted_reports, 1):
                row = {
                    "rank": rank,
                    "tic_id": r.tic_id,
                    "sector": r.sector,
                    "disposition": r.disposition,
                    "confidence_score": f"{r.confidence_score:.4f}",
                    "vetting_flags": ";".join(r.vetting_flags),
                }
                row.update(
                    {
                        k: f"{v:.6f}" if isinstance(v, float) else str(v)
                        for k, v in r.metrics.items()
                    }
                )
                writer.writerow(row)
        logger.info("Wrote CSV results to %s", csv_path)


def main():
    # Check for --init-config early to avoid required argument conflicts
    if "--init-config" in sys.argv:
        parser = argparse.ArgumentParser(
            description="Anomaly9 Phase 2: Multi-Target Batch Pipeline with Astrophysical Vetting",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
            add_help=False,
        )
        parser.add_argument("--config", type=str, default=None)
        parser.add_argument("--init-config", action="store_true")
        args, _ = parser.parse_known_args()

        config_path = Path(args.config) if args.config else Path("anomaly9.toml")
        generate_default_toml(config_path)
        sys.exit(0)

    parser = argparse.ArgumentParser(
        description="Anomaly9 Phase 2: Multi-Target Batch Pipeline with Astrophysical Vetting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Target selection
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--tic",
        type=str,
        help="Single TIC ID to process (e.g., '25155310' or 'TIC 25155310')",
    )
    target_group.add_argument(
        "--catalog",
        type=str,
        help="Path to catalog file (newline-separated TIC IDs or CSV with 'tic_id' column)",
    )

    # Mission & sector
    parser.add_argument(
        "--mission",
        type=str,
        default="TESS",
        choices=["TESS", "Kepler"],
        help="Mission name",
    )
    parser.add_argument(
        "--sectors",
        type=str,
        default=None,
        help="Comma-separated sector list (e.g., '1,2,3'). Default: all available.",
    )

    # Detection parameters
    parser.add_argument(
        "--period-min",
        type=float,
        default=0.5,
        help="Minimum trial period [days]",
    )
    parser.add_argument(
        "--period-max",
        type=float,
        default=10.0,
        help="Maximum trial period [days]",
    )
    parser.add_argument(
        "--period-step",
        type=float,
        default=0.002,
        help="Period step [days]",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.01,
        help="Isolation Forest contamination rate",
    )
    parser.add_argument(
        "--z-window",
        type=int,
        default=25,
        help="Rolling Z-score window size",
    )
    parser.add_argument(
        "--bls-top-n",
        type=int,
        default=5,
        help="Number of top BLS peaks to keep",
    )

    # Batch processing
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (1 = sequential)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=1.0,
        help="Delay between MAST queries [seconds]",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results",
    )
    parser.add_argument(
        "--diagnostics-dir",
        type=str,
        default="diagnostics",
        help="Directory for diagnostic plots",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/cache",
        help="Cache directory for FITS files",
    )
    parser.add_argument(
        "--html-dir",
        type=str,
        default=None,
        help="Directory to save interactive HTML vetting reports. If provided, generates HTML report for each target.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    # Catalog matching
    parser.add_argument(
        "--catalog-match",
        type=str,
        default="gaia,tic,exofop",
        help="Comma-separated catalogs to query: gaia,tic,exofop or 'none'",
    )
    parser.add_argument(
        "--skip-known-fp",
        action="store_true",
        help="Skip targets flagged as false positives in ExoFOP-TESS",
    )

    # Configuration & Database
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to TOML config file (default: anomaly9.toml or config/anomaly9.toml)",
    )
    parser.add_argument(
        "--init-config",
        action="store_true",
        help="Generate default anomaly9.toml and exit",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="sqlite:///candidates.db",
        help="SQLite database URL (default: sqlite:///candidates.db)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip TICs already stored in database",
    )

    args = parser.parse_args()

    setup_logging(args.verbose)

    # Load configuration
    cli_overrides = {}
    if args.period_min != 0.5:
        cli_overrides["detector.period_min"] = args.period_min
    if args.period_max != 10.0:
        cli_overrides["detector.period_max"] = args.period_max
    if args.period_step != 0.002:
        cli_overrides["detector.period_step"] = args.period_step
    if args.contamination != 0.01:
        cli_overrides["detector.contamination"] = args.contamination
    if args.z_window != 25:
        cli_overrides["detector.z_window"] = args.z_window
    if args.bls_top_n != 5:
        cli_overrides["detector.bls_top_n"] = args.bls_top_n
    if args.rate_limit != 1.0:
        cli_overrides["mast.rate_limit"] = args.rate_limit

    # Parse catalog match for CLI overrides
    catalog_match = args.catalog_match.lower().strip()
    if catalog_match == "none":
        cli_overrides["catalog.enable_gaia"] = False
        cli_overrides["catalog.enable_tic"] = False
        cli_overrides["catalog.enable_exofop"] = False
    else:
        catalogs = [c.strip() for c in catalog_match.split(",")]
        cli_overrides["catalog.enable_gaia"] = "gaia" in catalogs
        cli_overrides["catalog.enable_tic"] = "tic" in catalogs
        cli_overrides["catalog.enable_exofop"] = "exofop" in catalogs

    config = load_config(args.config, cli_overrides)

    # Initialize database
    db = CandidateDB(
        url=args.db,
        wal_mode=config.database.wal_mode,
        busy_timeout=config.database.busy_timeout,
    )

    # Create run entry
    import uuid

    run_id = str(uuid.uuid4())[:8]

    # Parse sectors
    if args.sectors:
        [int(s.strip()) for s in args.sectors.split(",")]

    # Parse target list
    tic_ids = []
    if args.tic:
        tic_id = normalize_target_id(args.tic, args.mission)
        tic_ids = [tic_id]
    elif args.catalog:
        tic_ids = parse_catalog(Path(args.catalog), args.mission)

    if not tic_ids:
        logger.error("No valid TIC IDs to process")
        sys.exit(1)

    logger.info("Processing %d target(s) with %d worker(s)", len(tic_ids), args.workers)
    logger.info("Config hash: %s, DB: %s", config.config_hash, args.db)

    # Prepare output directories
    output_dir = Path(config.output.output_dir)
    diagnostics_dir = Path(config.output.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    # Prepare HTML directory if requested
    html_dir = Path(args.html_dir) if args.html_dir else None

    # Run batch pipeline with config and database
    reports = run_batch_pipeline(
        tic_ids=tic_ids,
        config=config,
        db=db,
        run_id=run_id,
        skip_existing=args.skip_existing,
        max_workers=args.workers,
        rate_limit=config.mast.rate_limit,
        output_dir=output_dir,
        diagnostics_dir=diagnostics_dir,
        html_dir=html_dir,
    )

    # Write outputs (backward compatible)
    if reports:
        write_outputs(reports, output_dir)
        # Also export from database for parity
        db.export_to_csv_json(output_dir)

        # Print summary
        for _i, r in enumerate(sorted(reports, key=lambda x: x.confidence_score, reverse=True), 1):
            ", ".join(r.vetting_flags) if r.vetting_flags else "none"
        if diagnostics_dir.exists():
            pass
    else:
        logger.warning("No successful results to report")
        sys.exit(1)


if __name__ == "__main__":
    main()
