"""The slice of the Roboflow REST API that ``download_models.py`` uses (versions and exports).

The API takes the key as a query parameter, and ``requests`` quotes the whole URL in its errors, so
every call goes through ``_request``: a failure leaves this module as a ``RoboflowError`` that names
the path and the status, never the URL with its key (#138), and with no original exception attached
(``__context__`` would still hold the URL).
"""

from __future__ import annotations

import re
import time
from typing import Any

API = "https://api.roboflow.com"
POLL_INTERVAL_S = 10
POLL_MAX_ATTEMPTS = 60  # 10 min
_PENDING = ("generating", "pending", "queued")
_KEY_IN_TEXT = re.compile(r"api_key=[^&\s'\")]+")

# Auto-orient + 640x640 resize and light augmentation: the legacy YOLOv8 dataset (replaced by the
# RF-DETR flow of phase 2).
_NEW_VERSION: dict[str, Any] = {
    "preprocessing": {"auto-orient": True, "resize": {"format": "Stretch to", "width": 640, "height": 640}},
    "augmentation": {
        "outputs": 3,
        "flip": {"horizontal": True},
        "blur": {"pixels": 1.5},
        "brightness": {"brighten": True, "darken": False, "percent": 25},
    },
    "exports": ["YOLOv8"],
    "splitMethod": "Stratified",
    "targetSplit": {"train": 0.7, "val": 0.2, "test": 0.1},
}


class RoboflowError(RuntimeError):
    """A failed Roboflow call; the message never contains the API key."""


def _scrub(text: str, api_key: str) -> str:
    return _KEY_IN_TEXT.sub("api_key=***", text.replace(api_key, "***"))


def _request(method: str, path: str, api_key: str, *, json: Any = None) -> Any:
    """One call to ``{API}/{path}``; returns the response or raises RoboflowError (no key in it)."""
    import requests  # noqa: PLC0415 (lazy)

    try:
        resp = requests.request(method, f"{API}/{path}", params={"api_key": api_key}, json=json, timeout=30)
    except requests.RequestException as exc:
        failure = _scrub(str(exc), api_key)
    else:
        failure = ""
    if failure:  # raised outside the except block: no __context__ keeps the original, key included
        raise RoboflowError(f"{method} /{path}: {failure}")
    if resp.status_code >= 400:
        raise RoboflowError(f"{method} /{path}: HTTP {resp.status_code} {_scrub(resp.text[:200], api_key)}".strip())
    return resp


def get_latest_version(api_key: str, workspace: str, project: str) -> int | None:
    """The highest published version number, or None when the project has none."""
    data = _request("GET", f"{workspace}/{project}", api_key).json()
    versions = data.get("project", {}).get("versions", 0)
    return int(versions) if versions else None


def parse_version_id(payload: dict[str, Any]) -> int | None:
    """The version number in a generation response (Roboflow answers in several shapes)."""
    for key in ("version", "id", "versionId"):
        value = payload.get(key)
        if isinstance(value, dict):
            value = value.get("id") or value.get("version")
        candidate = str(value).split("/")[-1] if value is not None else ""
        if candidate.isdigit():
            return int(candidate)
    return None


def _wait_until_ready(api_key: str, workspace: str, project: str, version: int) -> None:
    for attempt in range(1, POLL_MAX_ATTEMPTS + 1):
        time.sleep(POLL_INTERVAL_S)
        try:
            data = _request("GET", f"{workspace}/{project}/{version}", api_key).json()
        except RoboflowError:
            continue  # transient while the version is being built
        status = data.get("version", {}).get("processing", "generating")
        print(f"  [{attempt}/{POLL_MAX_ATTEMPTS}] status={status}")
        if status not in _PENDING:
            return
    raise RoboflowError("version generation timed out after 10 min; try again later")


def generate_version(api_key: str, workspace: str, project: str) -> int:
    """Create a YOLOv8 dataset version and wait until it is ready."""
    print("No published versions found. Generating dataset version via Roboflow API…")
    payload = _request("POST", f"{workspace}/{project}/versions", api_key, json=_NEW_VERSION).json()
    version = parse_version_id(payload)
    if version is None:  # last resort: ask again after a short delay for the highest version
        time.sleep(5)
        version = get_latest_version(api_key, workspace, project)
    if not version:
        raise RoboflowError(
            "the version request was accepted but its id is unknown: check app.roboflow.com "
            "and set ROBOFLOW_VERSION=<n> in .env"
        )
    print(f"  Generation started (v{version}). Polling until ready…")
    _wait_until_ready(api_key, workspace, project, version)
    print(f"  Dataset version v{version} ready.")
    return version


def export_link(api_key: str, workspace: str, project: str, version: int) -> str:
    """The download link of the YOLOv8 export of a version."""
    data = _request("GET", f"{workspace}/{project}/{version}/yolov8", api_key).json()
    link = data.get("export", {}).get("link")
    if not link:
        raise RoboflowError("Roboflow returned no download link: does the YOLOv8 export exist for this version?")
    return str(link)
