from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "RQ1" / "scripts"),
)

from repo_classifier import classify_repository_heuristic, classify_repository_aimodel, CLASSIFIERS

import gitskills_duckdb

print("python version using")
print(sys.version)

# Get the path to the Python executable
python_path = sys.executable

# Get the version info
python_version = sys.version

print(f"Python Executable Path: {python_path}")
print(f"Python Version: {python_version}")





