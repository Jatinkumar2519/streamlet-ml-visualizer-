import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STREAMLIT_DIR = BASE_DIR / "streamlit_apps"
FLASK_DIR = BASE_DIR / "flask_ui"

PYTHON = sys.executable

apps = [
    ("linear.py", 8501),
    ("polynomial.py", 8502),
    ("ridge.py", 8503),
    ("lasso.py", 8504),
    ("elasticnet.py", 8505),
]

for app, port in apps:
    app_path = STREAMLIT_DIR / app
    subprocess.Popen([
        PYTHON, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", str(port),
        "--server.headless", "true"
    ])
    time.sleep(1)

# start flask
subprocess.Popen([PYTHON, str(FLASK_DIR / "app.py")])
