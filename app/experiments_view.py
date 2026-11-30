"""
Smart Session Guardian - Research Experiment & Benchmarking Module (experiments_view.py)

Provides:
- Web dashboard comparing Traditional Fixed MFA vs Adaptive Risk-Based MFA vs ML
- Real-time benchmark execution runner
- Interactive metrics visualization (Precision, Recall, F1, FPR, Friction, Latency)
- Direct CSV export of empirical benchmark data
"""

import os
from flask import Blueprint, render_template, request, jsonify, send_file, flash, redirect, url_for
from app.auth import login_required, admin_required
from experiments.evaluate import run_benchmark

experiments_bp = Blueprint("experiments", __name__, url_prefix="/experiments")

@experiments_bp.route("/")
@login_required
def index():
    """Renders the research experiments dashboard."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "experiments", "benchmark_results.csv")

    summary_data = None
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        summary_data = df.to_dict(orient="records")

    return render_template("experiments.html", summary=summary_data)

@experiments_bp.route("/api/run", methods=["POST"])
@login_required
@admin_required
def run_benchmark_api():
    """Executes the benchmark experiment dynamically and returns JSON results."""
    data = request.get_json() or {}
    sample_size = int(data.get("samples", 400))
    # Cap between 100 and 1000 for web responsiveness
    sample_size = max(100, min(1000, sample_size))

    res = run_benchmark(num_samples=sample_size)
    return jsonify({
        "success": True,
        "metrics": res["summary"],
        "total_samples": res["total_samples"]
    })

@experiments_bp.route("/download-csv")
@login_required
def download_csv():
    """Streams the research benchmark CSV for academic reporting."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "experiments", "benchmark_results.csv")

    if not os.path.exists(csv_path):
        # Run default benchmark if file doesn't exist yet
        run_benchmark(num_samples=400)

    return send_file(
        csv_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="smart_session_guardian_benchmark_results.csv"
    )


