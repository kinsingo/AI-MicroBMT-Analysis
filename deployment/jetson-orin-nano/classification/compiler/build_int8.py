"""Explicit-Q/DQ INT8 TensorRT build entry point; no implicit calibrator."""
import sys
from pathlib import Path


from build_engine import run

if __name__ == "__main__":
    sys.exit(run("int8"))

# Release copy prepared by the AI-MicroBMT authors. Source fingerprint and changes are described in deployment/source_manifest.csv and deployment/README.md.
