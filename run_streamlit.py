import sys
import os
import subprocess

project_root = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    print("Starting Health Coach")
    
    env = os.environ.copy()
    env['PYTHONPATH'] = project_root

    subprocess.run([
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "src/ui/streamlit_app.py",
        "--server.port=8501",
        "--server.address=localhost"
    ], env=env)
