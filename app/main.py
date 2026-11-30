"""
Smart Session Guardian - Flask Application Factory & Core Server (main.py)
"""

import os
from flask import Flask, render_template, redirect, url_for, g, request
from config import Config
from app.database import close_db, init_db
from app.auth import auth_bp, get_current_user, generate_csrf_token, verify_csrf
from app.employee import employee_bp
from app.admin import admin_bp
from app.simulation import simulation_bp
from app.experiments_view import experiments_bp

def create_app(config_class=Config):
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates"),
        static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    )
    app.config.from_object(config_class)

    # Register Database teardown
    app.teardown_appcontext(close_db)

    # Register Blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(employee_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(simulation_bp)
    app.register_blueprint(experiments_bp)

    # CSRF Enforcement
    @app.before_request
    def check_csrf():
        verify_csrf()

    # Context Processors for Templates
    @app.context_processor
    def inject_globals():
        return {
            "current_user": get_current_user(),
            "csrf_token": generate_csrf_token,
            "app_name": "Smart Session Guardian",
            "app_version": "2.4.0-ZeroTrust"
        }

    # Root Route
    @app.route("/")
    def index():
        user = get_current_user()
        if user:
            if user.get("role") == "admin":
                return redirect(url_for("admin.dashboard"))
            return redirect(url_for("employee.dashboard"))
        return redirect(url_for("auth.login"))

    # Custom Error Handlers
    @app.errorhandler(403)
    def forbidden_error(e):
        return render_template(
            "error.html",
            error_code=403,
            error_title="403 Zero-Trust Access Prohibited",
            error_message=str(getattr(e, "description", "Access denied by security policy."))
        ), 403

    @app.errorhandler(404)
    def not_found_error(e):
        return render_template(
            "error.html",
            error_code=404,
            error_title="404 Cloud Resource Not Found",
            error_message="The requested secure endpoint or document identifier does not exist."
        ), 404

    @app.errorhandler(500)
    def internal_error(e):
        return render_template(
            "error.html",
            error_code=500,
            error_title="500 Internal Security Exception",
            error_message="An internal server error occurred while verifying cryptographic tokens."
        ), 500

    return app

if __name__ == "__main__":
    app = create_app()
    # Initialize DB schema if not already present
    init_db(app)
    print("Zero-Trust Guardian starting on http://127.0.0.1:5000 ...")
    app.run(host="127.0.0.1", port=5000, debug=True)

