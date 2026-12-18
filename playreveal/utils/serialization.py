"""Shared serialization helpers for API routers."""

from __future__ import annotations

import json


def parse_hsv(raw: str | None) -> list[float]:
    """Parse stored dominant_color_hsv JSON string into a [H, S, V] float list."""
    if not raw:
        return [0.0, 0.0, 0.0]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return ([float(v) for v in parsed[:3]] + [0.0, 0.0, 0.0])[:3]
        if isinstance(parsed, dict):
            return [float(parsed.get("h", 0)), float(parsed.get("s", 0)), float(parsed.get("v", 0))]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return [0.0, 0.0, 0.0]
