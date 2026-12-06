"""Run from the repository root: python -m backend.app.main."""
import os
from pathlib import Path
import tempfile

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from .api.routes import api


def _cors_origins():
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]


def create_app():
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    app = Flask(__name__, static_folder=str(frontend / "src"), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024
    app.config["REPORTS_DIR"] = frontend.parent / "reports"
    app.config["SKLEARN_DATA_HOME"] = Path(tempfile.gettempdir()) / "csst106-sklearn-data"
    app.register_blueprint(api, url_prefix="/api")

    allowed_origins = _cors_origins()

    @app.before_request
    def handle_cors_preflight():
        if request.method == "OPTIONS" and request.path.startswith("/api/"):
            return "", 204

    @app.after_request
    def add_cors_headers(response):
        if request.path.startswith("/api/"):
            origin = (request.headers.get("Origin") or "").rstrip("/")
            if "*" in allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = "*"
            elif origin and origin in allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers.add("Vary", "Origin")
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Access-Control-Max-Age"] = "3600"
        return response

    @app.get("/")
    def index():
        return send_from_directory(frontend / "public", "index.html")

    @app.get("/health")
    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    return app


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    create_app().run(host=host, port=port)
