"""
Smart Session Guardian - Pytest Fixtures & Configuration (conftest.py)
"""

import os
import tempfile
import pytest
from app.main import create_app
from app.database import init_db, get_db
from config import TestConfig

@pytest.fixture
def app():
    # Use temporary file-based database for SQLite compatibility with multiple connections
    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    
    class RuntimeTestConfig(TestConfig):
        DATABASE_PATH = db_path
        TESTING = True
        WTF_CSRF_ENABLED = False
        SECRET_KEY = "test-secret-key-guardian-zero-trust"

    app = create_app(RuntimeTestConfig)
    
    with app.app_context():
        init_db(app)

    yield app

    os.close(db_fd)
    if os.path.exists(db_path):
        os.remove(db_path)

@pytest.fixture
def client(app):
    return app.test_client()

@pytest.fixture
def runner(app):
    return app.test_cli_runner()

