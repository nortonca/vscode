#!/usr/bin/env python3
"""Device-side export wrapper for /opt/cl-export/export.py."""

from cl1_data_framework.ibm_cos import main


if __name__ == "__main__":
    raise SystemExit(main(["export-once"]))
