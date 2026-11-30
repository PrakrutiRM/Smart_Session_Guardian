"""
Smart Session Guardian - Application Launcher (run.py)
"""

import os
import sys
from app.main import create_app
from app.database import init_db
from config import Config, BASE_DIR

def main():
    app = create_app(Config)
    
    print("[*] Initializing SQLite Zero-Trust Database & Seeding Baseline Accounts...")
    init_db(app)
    
    # Check if ML model is trained; if not, train it
    ml_path = Config.ML_MODEL_PATH
    if not os.path.exists(ml_path):
        print("[*] ML Model not detected. Training Isolation Forest on synthetic telemetry baseline...")
        try:
            from experiments.train_model import train_isolation_forest
            train_isolation_forest()
        except Exception as e:
            print(f"[!] Note: Machine Learning extension training deferred: {e}")

    # Check if research benchmark results exist; if not, run benchmark
    bench_path = os.path.join(Config.BASE_DIR, "experiments", "benchmark_results.csv")
    if not os.path.exists(bench_path):
        print("[*] Generating baseline research benchmark evaluation dataset...")
        try:
            from experiments.evaluate import run_benchmark
            run_benchmark(num_samples=300)
        except Exception as e:
            print(f"[!] Note: Baseline benchmark generation deferred: {e}")

    print("\n" + "="*70)
    print("   SMART SESSION GUARDIAN - ZERO-TRUST AUTHENTICATION SYSTEM")
    print("   Continuous Risk-Based Session Monitoring & XAI Decision Platform")
    print("="*70)
    print("   [+] SOC Administrator Account : admin@guardian.cloud    / Admin@Guardian2026!")
    print("   [+] Lead Employee Account     : alice.chen@guardian.cloud / Alice@Guardian2026!")
    print("   [+] Senior Analyst Account    : bob.miller@guardian.cloud  / Bob@Guardian2026!")
    print("   [+] Server running at         : http://127.0.0.1:5000")
    print("="*70 + "\n")

    app.run(host="127.0.0.1", port=5000, debug=True)

if __name__ == "__main__":
    main()

