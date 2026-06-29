"""
run_app.py
==========
One-click launcher for the Dialogue Summarization Streamlit application.

Usage::

    python run_app.py
"""

import importlib.util
import os
import subprocess
import sys


def check_requirements() -> None:
    """Verify that the critical Python packages are installed."""
    print("Checking dependencies ...")
    required = [
        "streamlit",
        "torch",
        "transformers",
        "pandas",
        "rouge_score",
        "sklearn",
        "plotly",
    ]
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]

    if missing:
        print(f"  Missing packages: {', '.join(missing)}")
        print("  Please run:  pip install -r requirements.txt")
        sys.exit(1)

    print("  All core dependencies found.")


def check_model_paths() -> None:
    """Emit a helpful warning when no local model checkpoint is detected."""
    project_root = os.path.dirname(os.path.abspath(__file__))

    candidates = [
        os.path.join(project_root, "Week3_Submission", "models", "t5_small_fast"),
        os.path.join(project_root, "models", "transformers", "t5_small_finetuned"),
        os.path.join(project_root, "models", "t5_small_finetuned"),
    ]

    found = False
    for path in candidates:
        if os.path.isfile(os.path.join(path, "config.json")):
            print(f"  Local model found: {path}")
            found = True
            break

    if not found:
        print(
            "  Warning: no local fine-tuned model detected.\n"
            "  The app will download the base model from HuggingFace Hub."
        )


def launch() -> None:
    """Start the Streamlit dev server."""
    project_root = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(project_root, "app", "app.py")

    if not os.path.isfile(app_path):
        print(f"  Error: {app_path} not found.")
        sys.exit(1)

    print(f"\n  Launching: streamlit run {app_path}\n")
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", app_path],
            cwd=project_root,
        )
    except KeyboardInterrupt:
        print("\n  App stopped.")


if __name__ == "__main__":
    print("=" * 56)
    print("  Dialogue Summarization — App Launcher")
    print("=" * 56)
    check_requirements()
    check_model_paths()
    launch()
