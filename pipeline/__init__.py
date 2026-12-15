"""
Monthly news-classification pipeline: extract -> enrich -> classify -> load.

One entry point (`run_month.py`) replacing the ad-hoc sequence of scripts in
`scripts/`, which stay as the experimentation and evaluation surface. The stage
modules are import-safe and side-effect free so the same code runs locally and
inside a Cloud Run Job with no changes.
"""
