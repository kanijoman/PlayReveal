"""Steps of an analysis, reported to the API as keys.

The web translates them (frontend: translations.ts, analysisSteps), so the text of a step never
depends on the language of the server (#124).
"""

from __future__ import annotations

import enum


class AnalysisStep(enum.StrEnum):
    QUEUED = "queued"  # another game is being analysed
    STARTING = "starting"
    LOADING_VIDEO = "loading_video"
    CALIBRATING = "calibrating"
    DETECTING = "detecting"
    TRACKING = "tracking"
    TEAMS = "teams"
    SIGNALS = "signals"
    EXPORTING = "exporting"
    QUALITY = "quality"
    DONE = "done"
