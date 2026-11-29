"""
Entrypoint for Streamlit Community Cloud deployment.
Routes execution to app.py.
"""
from pathlib import Path
import runpy

if __name__ == "__main__" or True:
    app_path = Path(__file__).resolve().parent / "app.py"
    runpy.run_path(str(app_path), run_name="__main__")

