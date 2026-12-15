"""
Input resolution: the same pipeline reads local paths when run from a laptop and
`gs://` URIs when run as a Cloud Run Job.

Everything downstream takes a `Path`, so a GCS object is fetched to a temp file
and its local path handed back. That keeps the stage modules free of any
knowledge about where they are running.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

GCS_PREFIX = "gs://"

# Filenames the monthly job expects under --input-prefix. The operator uploads
# two files from two different systems (see extract.py), so the convention names
# which is which rather than relying on either one's own export naming.
API_PATTERN = "{month}_api.csv"        # YouTube Data API: 標籤 + 影片描述
SHORTS_PATTERN = "{month}_shorts.csv"  # YouTube Studio: the month's Shorts list


def is_uri(path: str | Path) -> bool:
    return str(path).startswith(GCS_PREFIX)


def _split_uri(uri: str) -> tuple[str, str]:
    rest = uri[len(GCS_PREFIX):]
    bucket, _, blob = rest.partition("/")
    if not bucket or not blob:
        sys.exit(f"ERROR: malformed GCS URI: {uri}")
    return bucket, blob


def localize(path: str | Path, *, project: str | None = None) -> Path:
    """`gs://...` -> a downloaded temp file; a local path -> itself."""
    if not is_uri(path):
        return Path(path)

    from google.cloud import storage
    from google.api_core.exceptions import NotFound

    bucket_name, blob_name = _split_uri(str(path))
    client = storage.Client(project=project)
    blob = client.bucket(bucket_name).blob(blob_name)

    tmp = Path(tempfile.gettempdir()) / Path(blob_name).name
    try:
        blob.download_to_filename(str(tmp))
    except NotFound:
        sys.exit(f"ERROR: not found in GCS: {path}\n"
                 "       The monthly upload is missing. Nothing was written.")
    print(f"  fetched {path} -> {tmp.name} ({tmp.stat().st_size / 1e6:.1f} MB)")
    return tmp


def upload(local: Path, uri: str, *, project: str | None = None) -> str:
    """
    Copy a produced file out to GCS.

    Needed because a Cloud Run Job's filesystem dies with the container: the
    monthly CSV is what gets pasted into the workbook, so writing it only to
    /app/results makes the run look successful while producing nothing the
    operator can reach.
    """
    from google.cloud import storage

    bucket_name, blob_name = _split_uri(uri)
    client = storage.Client(project=project)
    client.bucket(bucket_name).blob(blob_name).upload_from_filename(str(local))
    print(f"  uploaded -> {uri}")
    return uri


def resolve_month_inputs(prefix: str, month: str, *, project: str | None = None
                         ) -> tuple[list[Path], Path | None]:
    """
    Convention-based lookup under `--input-prefix`, e.g.
    `gs://tp-news-classify/inputs` + `2026-08` ->
        inputs/2026-08_api.csv     (required)
        inputs/2026-08_shorts.csv  (optional — falls back to the workbook sheet)

    A missing API file is fatal: without tags and descriptions the run would
    still "succeed" while classifying every row on its bare title, which is a
    quietly worse result rather than an obvious failure.
    """
    base = prefix.rstrip("/")
    api = localize(f"{base}/{API_PATTERN.format(month=month)}", project=project)

    shorts_uri = f"{base}/{SHORTS_PATTERN.format(month=month)}"
    try:
        shorts = localize(shorts_uri, project=project)
    except SystemExit:
        print(f"  no {SHORTS_PATTERN.format(month=month)} in the bucket — "
              "falling back to the workbook's `shorts` sheet")
        shorts = None
    return [api], shorts
