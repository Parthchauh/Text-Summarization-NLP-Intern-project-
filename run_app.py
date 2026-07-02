"""
run_app.py - Application Launcher
==================================
Launch the Dialogue Summarizer web app.

Usage:
    python run_app.py                 -> Starts FastAPI server (default)
    python run_app.py --legacy        -> Starts legacy Streamlit app
    python run_app.py --port 8080     -> Custom port
"""

import argparse
import importlib.util
import os
import subprocess
import sys


def check_deps(mode="fastapi"):
    """Check critical packages are installed."""
    print("  Checking dependencies...")

    if mode == "fastapi":
        required = ["fastapi", "uvicorn", "torch", "transformers", "rouge_score"]
    else:
        required = ["streamlit", "torch", "transformers", "pandas", "rouge_score", "plotly"]

    missing = [p for p in required if importlib.util.find_spec(p) is None]
    if missing:
        print(f"  [!] Missing: {', '.join(missing)}")
        print("  Run: pip install -r requirements.txt")
        sys.exit(1)
    print("  [OK] All dependencies found.")


def launch_fastapi(port: int = 8000):
    """Start FastAPI server with uvicorn."""
    project_root = os.path.dirname(os.path.abspath(__file__))
    print(f"\n  >> Starting FastAPI server on http://localhost:{port}")
    print(f"  Project root: {project_root}")
    print(f"  Open http://localhost:{port} in your browser\n")

    try:
        subprocess.run(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "0.0.0.0", "--port", str(port), "--reload"],
            cwd=project_root,
        )
    except KeyboardInterrupt:
        print("\n  App stopped.")


def launch_streamlit():
    """Start legacy Streamlit app."""
    project_root = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(project_root, "app", "legacy_streamlit.py")

    if not os.path.isfile(app_path):
        print(f"  [!] Error: {app_path} not found.")
        sys.exit(1)

    print(f"\n  >> Launching Streamlit: {app_path}\n")
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", app_path],
            cwd=project_root,
        )
    except KeyboardInterrupt:
        print("\n  App stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dialogue Summarizer - App Launcher")
    parser.add_argument("--legacy", action="store_true",
                        help="Launch the legacy Streamlit app instead of FastAPI")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port for FastAPI server (default: 8000)")
    args = parser.parse_args()

    print("=" * 50)
    print("  Dialogue Summarization - App Launcher")
    print("=" * 50)

    if args.legacy:
        check_deps(mode="streamlit")
        launch_streamlit()
    else:
        check_deps(mode="fastapi")
        launch_fastapi(port=args.port)
