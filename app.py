"""
Smart Session Guardian - Main Application Server (app.py)

Entry point to launch the Flask application server:
    python app.py
or:
    python run.py
"""

import os
import sys

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run import main

if __name__ == "__main__":
    main()
