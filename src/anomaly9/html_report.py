"""
Anomaly9 Interactive HTML Vetting Report
=========================================
Generates a self-contained, dark-mode interactive HTML diagnostic report
for a vetted exoplanet candidate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from anomaly9.detector import DetectionReport
from anomaly9.pipeline import LightCurveData
from anomaly9.vetting import VettingReport

logger = logging.getLogger("anomaly9.html_report")


def _downsample(time: np.ndarray, flux: np.ndarray, max_points: int = 3000) -> tuple:
    """Downsample time series for efficient JS rendering while preserving shape."""
    n = len(time)
    if n <= max_points:
        return time.tolist(), flux.tolist()
    step = n // max_points + 1
    return time[::step].tolist(), flux[::step].tolist()


def _prepare_phase_folded_data(
    data: LightCurveData, bls_best, max_points: int = 2000
) -> dict[str, Any]:
    """Prepare phase-folded transit data for Plotly."""
    if bls_best is None:
        return {"phase": [], "flux": [], "model_phase": [], "model_flux": []}

    period = bls_best.period_d
    t0 = bls_best.t0_bjd
    duration = bls_best.duration_d
    depth = bls_best.depth_ppm / 1e6

    phase = ((data.time - t0) % period) / period
    phase = (phase + 0.5) % 1.0 - 0.5

    sort_idx = np.argsort(phase)
    phase_sorted = phase[sort_idx]
    flux_sorted = data.flux[sort_idx]

    phase_ds, flux_ds = _downsample(phase_sorted, flux_sorted, max_points)

    n_bins = min(100, len(phase_sorted) // 10)
    bin_edges = np.linspace(-0.5, 0.5, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_means = np.zeros(n_bins)
    bin_stds = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (phase_sorted >= bin_edges[i]) & (phase_sorted < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_means[i] = float(np.median(flux_sorted[mask]))
            bin_stds[i] = float(np.std(flux_sorted[mask]))
        else:
            bin_means[i] = float("nan")
            bin_stds[i] = float("nan")

    in_transit_model = np.abs(bin_centers) < (duration / period / 2)
    model_flux = np.ones_like(bin_centers)
    model_flux[in_transit_model] -= depth

    return {
        "phase": phase_ds,
        "flux": flux_ds,
        "bin_centers": bin_centers.tolist(),
        "bin_means": bin_means.tolist(),
        "bin_stds": bin_stds.tolist(),
        "model_phase": bin_centers.tolist(),
        "model_flux": model_flux.tolist(),
        "transit_center_phase": 0.0,
        "transit_duration_phase": float(duration / period / 2),
    }


def _prepare_anomaly_timeline(
    data: LightCurveData,
    report: DetectionReport,
) -> dict[str, Any]:
    """Prepare anomaly score timeline data."""
    time = data.time
    flux = data.flux
    z = report.zscore
    flags = report.iforest_flags

    time_ds, flux_ds = _downsample(time, flux, 5000)
    time_ds_z, z_ds = _downsample(time, z, 5000)
    time_ds_flags, flags_ds = _downsample(time, flags.astype(float), 5000)

    anomaly_times = time[flags].tolist() if flags.any() else []
    anomaly_flux = flux[flags].tolist() if flags.any() else []
    anomaly_z = z[flags].tolist() if flags.any() else []

    return {
        "time": time_ds,
        "flux": flux_ds,
        "z_time": time_ds_z,
        "z_score": z_ds,
        "flags_time": time_ds_flags,
        "flags": [bool(f) for f in flags_ds],
        "anomaly_times": anomaly_times,
        "anomaly_flux": anomaly_flux,
        "anomaly_z": anomaly_z,
        "z_threshold": -4.0,
    }


def _prepare_vetting_checks(vet_report: VettingReport) -> list[dict[str, Any]]:
    """Prepare vetting check details for rendering."""
    checks = []
    for c in vet_report.check_details:
        check_name = c["name"].replace("_", " ").title()
        checks.append(
            {
                "name": check_name,
                "key": c["name"],
                "passed": bool(c["passed"]),
                "value": float(c["value"]) if c["value"] is not None else None,
                "threshold": float(c["threshold"]) if c["threshold"] is not None else None,
                "description": c["description"],
            }
        )
    return checks


def _get_disposition_badge_class(disposition: str) -> str:
    """Get CSS class for disposition badge."""
    disposition = disposition.upper()
    if disposition == "CANDIDATE":
        return "badge-candidate"
    elif disposition == "FALSE_POSITIVE":
        return "badge-false-positive"
    else:
        return "badge-ambiguous"


def _get_confidence_color(confidence: float) -> str:
    """Get color for confidence score."""
    if confidence >= 0.8:
        return "#1b9e77"
    elif confidence >= 0.6:
        return "#d95f02"
    else:
        return "#e7298a"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Anomaly9 Vetting Report: {tic_id}</title>
    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <style>
        :root {{
            --bg-primary: #0B1120;
            --bg-card: #11192C;
            --bg-elevated: #17213A;
            --text-primary: #E8EBF0;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
            --accent-blue: #4C72B0;
            --accent-green: #1B9E77;
            --accent-orange: #D95F02;
            --accent-red: #E7298A;
            --accent-purple: #7570B3;
            --accent-yellow: #F0E442;
            --border-color: #1E2A44;
            --font-mono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
            --font-ui: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: var(--font-ui);
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            min-height: 100vh;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem 1.5rem;
        }}

        header {{
            margin-bottom: 2rem;
            padding-bottom: 1.5rem;
            border-bottom: 1px solid var(--border-color);
        }}

        .header-top {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 1rem;
            margin-bottom: 1rem;
        }}

        h1 {{
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}

        .target-name {{
            font-family: var(--font-mono);
            font-size: 1.25rem;
            color: var(--accent-blue);
        }}

        .badges {{
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}

        .badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.35rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        .badge-candidate {{
            background: rgba(27, 158, 119, 0.15);
            color: var(--accent-green);
            border: 1px solid rgba(27, 158, 119, 0.3);
        }}

        .badge-false-positive {{
            background: rgba(231, 41, 138, 0.15);
            color: var(--accent-red);
            border: 1px solid rgba(231, 41, 138, 0.3);
        }}

        .badge-ambiguous {{
            background: rgba(217, 95, 2, 0.15);
            color: var(--accent-orange);
            border: 1px solid rgba(217, 95, 2, 0.3);
        }}

        .badge-mission {{
            background: rgba(76, 114, 176, 0.15);
            color: var(--accent-blue);
            border: 1px solid rgba(76, 114, 176, 0.3);
        }}

        .header-meta {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            font-size: 0.875rem;
            color: var(--text-secondary);
        }}

        .meta-item {{
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }}

        .meta-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }}

        .meta-value {{
            font-family: var(--font-mono);
            font-size: 0.875rem;
            color: var(--text-primary);
        }}

        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }}

        .card-title {{
            font-size: 1.125rem;
            font-weight: 600;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .card-title::before {{
            content: "";
            width: 4px;
            height: 24px;
            background: var(--accent-blue);
            border-radius: 2px;
        }}

        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 1rem;
        }}

        .metric {{
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
        }}

        .metric-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}

        .metric-value {{
            font-family: var(--font-mono);
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--text-primary);
        }}

        .metric-value.confidence {{
            color: {confidence_color};
        }}

        .checks-list {{
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }}

        .check-item {{
            display: flex;
            align-items: center;
            gap: 1rem;
            padding: 0.75rem 1rem;
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            transition: border-color 0.2s;
        }}

        .check-item:hover {{
            border-color: var(--accent-blue);
        }}

        .check-status {{
            width: 12px;
            height: 12px;
            border-radius: 3px;
            flex-shrink: 0;
        }}

        .check-status.pass {{
            background: var(--accent-green);
            box-shadow: 0 0 8px var(--accent-green);
        }}

        .check-status.fail {{
            background: var(--accent-red);
            box-shadow: 0 0 8px var(--accent-red);
        }}

        .check-info {{
            flex: 1;
            min-width: 0;
        }}

        .check-name {{
            font-weight: 500;
            font-size: 0.875rem;
        }}

        .check-description {{
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 0.125rem;
        }}

        .check-metrics {{
            display: flex;
            gap: 1rem;
            font-family: var(--font-mono);
            font-size: 0.75rem;
            color: var(--text-secondary);
        }}

        .check-value {{
            color: var(--text-primary);
        }}

        .check-threshold {{
            color: var(--text-muted);
        }}

        .plot-container {{
            width: 100%;
            height: 400px;
            background: var(--bg-elevated);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            overflow: hidden;
        }}

        .plots-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 1.5rem;
        }}

        @media (max-width: 1200px) {{
            .plots-grid {{
                grid-template-columns: 1fr;
            }}
        }}

        .timeline-grid {{
            display: grid;
            grid-template-columns: 1fr;
            gap: 1rem;
        }}

        .plot-half {{
            height: 350px;
        }}

        footer {{
            margin-top: 3rem;
            padding-top: 1.5rem;
            border-top: 1px solid var(--border-color);
            text-align: center;
            color: var(--text-muted);
            font-size: 0.8rem;
        }}

        footer a {{
            color: var(--accent-blue);
            text-decoration: none;
        }}

        footer a:hover {{
            text-decoration: underline;
        }}

        .loading {{
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100%;
            color: var(--text-muted);
        }}

        .spinner {{
            width: 24px;
            height: 24px;
            border: 3px solid var(--border-color);
            border-top-color: var(--accent-blue);
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-right: 0.75rem;
        }}

        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}

        .plotly-graph-div {{
            outline: none;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="header-top">
                <div>
                    <h1>Anomaly9 Vetting Report</h1>
                    <div class="target-name">{tic_id} <span style="color: var(--text-secondary);">({target_name})</span></div>
                </div>
                <div class="badges">
                    <span class="badge {disposition_class}">{disposition}</span>
                    <span class="badge badge-mission">{mission}</span>
                    <span class="badge" style="background: rgba(117, 112, 179, 0.15); color: var(--accent-purple); border-color: rgba(117, 112, 179, 0.3);">Sector {sector}</span>
                </div>
            </div>
            <div class="header-meta">
                <div class="meta-item">
                    <span class="meta-label">TIC ID</span>
                    <span class="meta-value">{tic_id}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Mission / Sector</span>
                    <span class="meta-value">{mission} / Sector {sector}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">T_eff</span>
                    <span class="meta-value">{teff} K</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Stellar Radius</span>
                    <span class="meta-value">{stellar_radius} R☉</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Stellar Density</span>
                    <span class="meta-value">{stellar_density} g/cm³</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">ExoFOP Status</span>
                    <span class="meta-value">{exofop_status}</span>
                </div>
            </div>
        </header>

        <section class="card">
            <h2 class="card-title">Astrophysical Parameters</h2>
            <div class="metrics-grid">
                <div class="metric">
                    <div class="metric-label">Orbital Period</div>
                    <div class="metric-value">{period:.4f} days</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Mid-Transit Time (T0)</div>
                    <div class="metric-value">{t0:.4f} BJD</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Transit Duration</div>
                    <div class="metric-value">{duration:.4f} days</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Transit Depth</div>
                    <div class="metric-value">{depth:.1f} ppm</div>
                </div>
                <div class="metric">
                    <div class="metric-label">BLS SNR</div>
                    <div class="metric-value">{snr:.1f}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Confidence Score</div>
                    <div class="metric-value confidence">{confidence:.3f}</div>
                </div>
            </div>
        </section>

        <section class="card">
            <h2 class="card-title">Vetting Flags</h2>
            <div class="badges" style="flex-wrap: wrap;">
                {vetting_flags_html}
            </div>
        </section>

        <section class="card">
            <h2 class="card-title">Vetting Check Results</h2>
            <div class="checks-list" id="checks-list">
                {checks_html}
            </div>
        </section>

        <section class="card">
            <h2 class="card-title">Light Curves</h2>
            <div class="plots-grid">
                <div class="plot-container" id="plot-raw"></div>
                <div class="plot-container" id="plot-detrended"></div>
            </div>
        </section>

        <section class="card">
            <h2 class="card-title">Phase-Folded Transit</h2>
            <div class="plot-container" id="plot-phase-folded"></div>
        </section>

        <section class="card">
            <h2 class="card-title">Anomaly Score Timeline</h2>
            <div class="timeline-grid">
                <div class="plot-container plot-half" id="plot-anomaly-flux"></div>
                <div class="plot-container plot-half" id="plot-anomaly-zscore"></div>
            </div>
        </section>

        <section class="card">
            <h2 class="card-title">BLS Periodogram</h2>
            <div class="plot-container" id="plot-bls-periodogram"></div>
        </section>

        <footer>
            <p>Generated by <a href="https://github.com/baatouchehoussem/Anomaly9" target="_blank">Anomaly9</a> v1.0.0</p>
            <p>NASA MAST Data Ingestion, Detrending, Dual Detection Engine & Astrophysical Vetting Pipeline</p>
        </footer>
    </div>

    <script>
        // Data embedded as JSON
        const rawData = {raw_data_json};

        const detrendedData = {detrended_data_json};

        const phaseData = {phase_data_json};

        const anomalyData = {anomaly_data_json};

        const blsData = {bls_data_json};

        const layoutDark = {{
            paper_bgcolor: '#0B1120',
            plot_bgcolor: '#11192C',
            font: {{ family: 'Inter, sans-serif', color: '#E8EBF0', size: 12 }},
            xaxis: {{
                gridcolor: '#1E2A44',
                zerolinecolor: '#1E2A44',
                showgrid: true,
                title: {{ font: {{ color: '#9CA3AF' }} }},
                tickfont: {{ color: '#9CA3AF' }},
            }},
            yaxis: {{
                gridcolor: '#1E2A44',
                zerolinecolor: '#1E2A44',
                showgrid: true,
                title: {{ font: {{ color: '#9CA3AF' }} }},
                tickfont: {{ color: '#9CA3AF' }},
            }},
            legend: {{
                bgcolor: 'rgba(17, 25, 44, 0.9)',
                bordercolor: '#1E2A44',
                font: {{ color: '#E8EBF0' }},
            }},
            margin: {{ t: 40, r: 20, b: 50, l: 60 }},
            hovermode: 'x unified',
            hoverlabel: {{
                bgcolor: '#17213A',
                bordercolor: '#1E2A44',
                font: {{ color: '#E8EBF0', family: 'Inter, sans-serif' }},
            }},
        }};

        function createRawPlot() {{
            const traces = [
                {{
                    x: rawData.time,
                    y: rawData.flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Cleaned Flux',
                    marker: {{ size: 3, color: '#4C72B0', opacity: 0.6 }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Flux: %{{y:.6f}}<extra></extra>',
                }},
                {{
                    x: rawData.trend_time,
                    y: rawData.trend,
                    type: 'scattergl',
                    mode: 'lines',
                    name: 'Savitzky-Golay Trend',
                    line: {{ color: '#C44E52', width: 1.5 }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Trend: %{{y:.6f}}<extra></extra>',
                }},
            ];
            const layout = {{
                ...layoutDark,
                title: {{ text: 'Raw Flux & Detrending Trend', font: {{ size: 14 }} }},
                xaxis: {{ ...layoutDark.xaxis, title: 'Time [BJD]' }},
                yaxis: {{ ...layoutDark.yaxis, title: 'Normalized Flux' }},
            }};
            Plotly.newPlot('plot-raw', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        function createDetrendedPlot() {{
            const traces = [
                {{
                    x: detrendedData.time,
                    y: detrendedData.flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Detrended Flux',
                    marker: {{ size: 3, color: '#555555', opacity: 0.5 }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Flux: %{{y:.6f}}<extra></extra>',
                }},
            ];

            // Add anomaly events
            if (anomalyData.anomaly_times && anomalyData.anomaly_times.length > 0) {{
                traces.push({{
                    x: anomalyData.anomaly_times,
                    y: anomalyData.anomaly_flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Isolation Forest Anomaly',
                    marker: {{ size: 10, color: '#D95F02', symbol: 'circle' }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Flux: %{{y:.6f}}<extra>Anomaly</extra>',
                }});
            }}

            const layout = {{
                ...layoutDark,
                title: {{ text: 'Detrended Flux & Anomalies', font: {{ size: 14 }} }},
                xaxis: {{ ...layoutDark.xaxis, title: 'Time [BJD]' }},
                yaxis: {{ ...layoutDark.yaxis, title: 'Detrended Flux' }},
            }};
            Plotly.newPlot('plot-detrended', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        function createPhaseFoldedPlot() {{
            if (!phaseData.phase || phaseData.phase.length === 0) {{
                document.getElementById('plot-phase-folded').innerHTML = '<div class="loading">No BLS detection available</div>';
                return;
            }}

            const traces = [
                {{
                    x: phaseData.phase,
                    y: phaseData.flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Detrended Flux',
                    marker: {{ size: 4, color: '#555555', opacity: 0.5 }},
                    hovertemplate: 'Phase: %{{x:.4f}}<br>Flux: %{{y:.6f}}<extra></extra>',
                }},
                {{
                    x: phaseData.bin_centers,
                    y: phaseData.bin_means,
                    type: 'scatter',
                    mode: 'markers',
                    name: 'Binned',
                    marker: {{ size: 5, color: '#1B9E77' }},
                    error_y: {{
                        type: 'data',
                        array: phaseData.bin_stds,
                        color: '#1B9E77',
                        thickness: 1.5,
                        width: 3,
                    }},
                    hovertemplate: 'Phase: %{{x:.4f}}<br>Flux: %{{y:.6f}}<extra>Binned</extra>',
                }},
                {{
                    x: phaseData.model_phase,
                    y: phaseData.model_flux,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'BLS Transit Model',
                    line: {{ color: '#C44E52', width: 2 }},
                    hovertemplate: 'Phase: %{{x:.4f}}<br>Model: %{{y:.6f}}<extra>Model</extra>',
                }},
                {{
                    x: [phaseData.transit_center_phase, phaseData.transit_center_phase],
                    y: [0.95, 1.05],
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Transit Center',
                    line: {{ color: '#D95F02', width: 1.5, dash: 'dot' }},
                    showlegend: false,
                    hoverinfo: 'skip',
                }},
            ];

            const layout = {{
                ...layoutDark,
                title: {{ text: 'Phase-Folded Transit Light Curve', font: {{ size: 14 }} }},
                xaxis: {{
                    ...layoutDark.xaxis,
                    title: 'Phase (days from transit center)',
                    range: [-0.15, 0.15],
                }},
                yaxis: {{ ...layoutDark.yaxis, title: 'Normalized Flux' }},
            }};
            Plotly.newPlot('plot-phase-folded', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        function createAnomalyFluxPlot() {{
            const traces = [
                {{
                    x: anomalyData.time,
                    y: anomalyData.flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Detrended Flux',
                    marker: {{ size: 3, color: '#555555', opacity: 0.5 }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Flux: %{{y:.6f}}<extra></extra>',
                }},
            ];

            if (anomalyData.anomaly_times && anomalyData.anomaly_times.length > 0) {{
                traces.push({{
                    x: anomalyData.anomaly_times,
                    y: anomalyData.anomaly_flux,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Anomaly Event',
                    marker: {{ size: 10, color: '#D95F02', symbol: 'diamond' }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Flux: %{{y:.6f}}<extra>Anomaly</extra>',
                }});
            }}

            const layout = {{
                ...layoutDark,
                title: {{ text: 'Detrended Flux with Anomaly Events', font: {{ size: 14 }} }},
                xaxis: {{ ...layoutDark.xaxis, title: 'Time [BJD]' }},
                yaxis: {{ ...layoutDark.yaxis, title: 'Detrended Flux' }},
            }};
            Plotly.newPlot('plot-anomaly-flux', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        function createAnomalyZScorePlot() {{
            const traces = [
                {{
                    x: anomalyData.z_time,
                    y: anomalyData.z_score,
                    type: 'scattergl',
                    mode: 'lines',
                    name: 'Robust Z-Score',
                    line: {{ color: '#333333', width: 0.8 }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Z-Score: %{{y:.2f}}<extra></extra>',
                }},
            ];

            const flagTimes = [];
            const flagZScores = [];
            for (let i = 0; i < anomalyData.flags_time.length; i++) {{
                if (anomalyData.flags[i]) {{
                    flagTimes.push(anomalyData.flags_time[i]);
                    flagZScores.push(anomalyData.z_score[i]);
                }}
            }}

            if (flagTimes.length > 0) {{
                traces.push({{
                    x: flagTimes,
                    y: flagZScores,
                    type: 'scattergl',
                    mode: 'markers',
                    name: 'Isolation Forest Flag',
                    marker: {{ size: 8, color: '#E7298A', symbol: 'triangle-up' }},
                    hovertemplate: 'Time: %{{x:.4f}} BJD<br>Z-Score: %{{y:.2f}}<extra>Flagged</extra>',
                }});
            }}

            traces.push({{
                x: [anomalyData.time[0], anomalyData.time[anomalyData.time.length - 1]],
                y: [anomalyData.z_threshold, anomalyData.z_threshold],
                type: 'scatter',
                mode: 'lines',
                name: 'Z = -4 Threshold',
                line: {{ color: '#D95F02', width: 1.2, dash: 'dot' }},
                hoverinfo: 'skip',
            }});

            const layout = {{
                ...layoutDark,
                title: {{ text: 'Robust Rolling Z-Score & Anomaly Flags', font: {{ size: 14 }} }},
                xaxis: {{ ...layoutDark.xaxis, title: 'Time [BJD]' }},
                yaxis: {{ ...layoutDark.yaxis, title: 'Robust Z-Score' }},
            }};
            Plotly.newPlot('plot-anomaly-zscore', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        function createBLSPeriodogramPlot() {{
            if (!blsData.periods || blsData.periods.length === 0) {{
                document.getElementById('plot-bls-periodogram').innerHTML = '<div class="loading">No BLS periodogram data available</div>';
                return;
            }}

            const traces = [
                {{
                    x: blsData.periods,
                    y: blsData.powers,
                    type: 'scattergl',
                    mode: 'lines',
                    name: 'BLS Power (SNR)',
                    line: {{ color: '#7570B3', width: 1 }},
                    hovertemplate: 'Period: %{{x:.4f}} d<br>SNR: %{{y:.2f}}<extra></extra>',
                }},
            ];

            const layout = {{
                ...layoutDark,
                title: {{ text: 'BLS Periodogram', font: {{ size: 14 }} }},
                xaxis: {{ ...layoutDark.xaxis, title: 'Trial Period [days]' }},
                yaxis: {{ ...layoutDark.yaxis, title: 'BLS Power (SNR)' }},
            }};
            Plotly.newPlot('plot-bls-periodogram', traces, layout, {{ responsive: true, displayModeBar: true }});
        }}

        // Initialize all plots
        document.addEventListener('DOMContentLoaded', () => {{
            createRawPlot();
            createDetrendedPlot();
            createPhaseFoldedPlot();
            createAnomalyFluxPlot();
            createAnomalyZScorePlot();
            createBLSPeriodogramPlot();
        }});
    </script>
</body>
</html>"""


def generate_html_report(
    data: LightCurveData,
    det_report: DetectionReport,
    vet_report: VettingReport,
    output_path: Path,
) -> None:
    """
    Generate a self-contained, dark-mode interactive HTML diagnostic report.

    Parameters
    ----------
    data : LightCurveData
        Processed light curve data (raw and detrended).
    det_report : DetectionReport
        Detection engine report (BLS + Isolation Forest).
    vet_report : VettingReport
        Astrophysical vetting report with disposition and checks.
    output_path : Path
        Path to write the HTML file.
    """
    # Prepare data for JS
    time_raw, flux_raw = _downsample(data.time, data.raw_flux)
    time_det, flux_det = _downsample(data.time, data.flux)

    trend = (data.raw_flux / data.flux).tolist()
    time_trend, trend_ds = _downsample(data.time, np.array(trend))

    phase_folded = _prepare_phase_folded_data(data, det_report.bls_best)
    anomaly_timeline = _prepare_anomaly_timeline(data, det_report)
    vetting_checks = _prepare_vetting_checks(vet_report)

    # BLS periodogram data
    bls_periods = []
    bls_powers = []
    if det_report.bls_best is not None and det_report.bls_best.periods is not None:
        bls_periods = det_report.bls_best.periods.tolist()
        bls_powers = det_report.bls_best.powers.tolist()

    # Metadata
    metadata = data.metadata
    target_name = metadata.get("target_name", data.target)
    mission = metadata.get("mission", data.mission)
    sector = metadata.get("sector", "unknown")
    teff = metadata.get("teff", "N/A")

    # Stellar params from catalog enrichment
    stellar_radius = vet_report.metrics.get("stellar_radius_rsun", "N/A")
    stellar_density = vet_report.metrics.get("stellar_density_gcc", "N/A")

    # ExoFOP status
    exofop_status = "Unknown"
    if "exofop" in str(vet_report.metrics).lower():
        exofop_status = "Queried"

    disposition_class = _get_disposition_badge_class(vet_report.disposition)
    confidence_color = _get_confidence_color(vet_report.confidence_score)

    # Build vetting flags HTML
    if vet_report.vetting_flags:
        vetting_flags_html = "".join(
            f'<span class="badge" style="background: rgba(231, 41, 138, 0.15); color: var(--accent-red); border-color: rgba(231, 41, 138, 0.3);">{flag}</span>'
            for flag in vet_report.vetting_flags
        )
    else:
        vetting_flags_html = '<span class="badge" style="background: rgba(27, 158, 119, 0.15); color: var(--accent-green); border-color: rgba(27, 158, 119, 0.3);">No Flags</span>'

    # Build checks HTML
    checks_html_parts = []
    for c in vetting_checks:
        status_class = "pass" if c["passed"] else "fail"
        value_str = f"{c['value']:.4f}" if c["value"] is not None else "N/A"
        threshold_str = f"{c['threshold']:.4f}" if c["threshold"] is not None else "N/A"
        checks_html_parts.append(f"""
        <div class="check-item">
            <div class="check-status {status_class}"></div>
            <div class="check-info">
                <div class="check-name">{c["name"]}</div>
                <div class="check-description">{c["description"]}</div>
            </div>
            <div class="check-metrics">
                <span class="check-value">Value: <span class="check-value">{value_str}</span></span>
                <span class="check-threshold">Threshold: <span class="check-threshold">{threshold_str}</span></span>
            </div>
        </div>
        """)
    checks_html = "".join(checks_html_parts)

    # Prepare JSON data
    raw_data_json = json.dumps(
        {
            "time": time_raw,
            "flux": flux_raw,
            "trend_time": time_trend,
            "trend": trend_ds,
        }
    )

    detrended_data_json = json.dumps(
        {
            "time": time_det,
            "flux": flux_det,
        }
    )

    phase_data_json = json.dumps(phase_folded)
    anomaly_data_json = json.dumps(anomaly_timeline)
    bls_data_json = json.dumps(
        {
            "periods": bls_periods,
            "powers": bls_powers,
        }
    )

    # Format the template
    html = HTML_TEMPLATE.format(
        tic_id=vet_report.tic_id,
        target_name=target_name,
        mission=mission,
        sector=sector,
        teff=teff,
        stellar_radius=stellar_radius,
        stellar_density=stellar_density,
        exofop_status=exofop_status,
        disposition=vet_report.disposition,
        disposition_class=disposition_class,
        confidence_color=confidence_color,
        period=vet_report.metrics.get("period_d", 0),
        t0=vet_report.metrics.get("t0_bjd", 0),
        duration=vet_report.metrics.get("duration_d", 0),
        depth=vet_report.metrics.get("depth_ppm", 0),
        snr=vet_report.metrics.get("snr", 0),
        confidence=vet_report.confidence_score,
        vetting_flags_html=vetting_flags_html,
        checks_html=checks_html,
        raw_data_json=raw_data_json,
        detrended_data_json=detrended_data_json,
        phase_data_json=phase_data_json,
        anomaly_data_json=anomaly_data_json,
        bls_data_json=bls_data_json,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Saved interactive HTML vetting report to %s", output_path)


def generate_html_report_from_vetting(
    data: LightCurveData,
    det_report: DetectionReport,
    vet_report: VettingReport,
    output_path: Path,
) -> None:
    """Alias for generate_html_report for clarity."""
    generate_html_report(data, det_report, vet_report, output_path)
