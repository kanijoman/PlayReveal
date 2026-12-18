"""Heavy libraries load when used, not when the API starts (#98).

CLAUDE.md: cv2, torch, ultralytics, sklearn and transformers are imported inside the functions
that need them. Importing the app eagerly cost seconds on every start, --reload and test, and
loaded CUDA/torch into processes that never run a model (ABI risk).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_HEAVY = ("torch", "transformers", "sklearn", "cv2", "ultralytics", "supervision")

# The tree under test: -I ignores PYTHONPATH (red_proof.py selects the base worktree with it) and an
# editable install would otherwise win, so the child gets this checkout's root explicitly.
_ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import sys
sys.path.insert(0, {root!r})
import {module}
loaded = [m for m in {heavy!r} if m in sys.modules]
print(",".join(loaded))
"""


@pytest.mark.parametrize(
    "module",
    [
        "playreveal.api.main",
        "playreveal.identification.team_clusterer",
        "playreveal.identification.color_extractor",
        "playreveal.court.homography",
        "playreveal.ingestion.video_reader",
        "playreveal.ingestion.preprocessor",
        "playreveal.visualization.bird_eye_view",
        "playreveal.visualization.debug_overlay",
    ],
)
def test_importing_the_module_loads_no_heavy_library_regression(module: str) -> None:
    """Symptom: `import playreveal.api.main` took 5-20 s and left torch, transformers and cv2 loaded."""
    out = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-I", "-c", _PROBE.format(root=str(_ROOT), module=module, heavy=_HEAVY)],
        capture_output=True, text=True, timeout=120, check=True,
    ).stdout.strip()
    assert out == "", f"importing {module} loaded: {out}"
