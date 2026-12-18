"""Count the frames whose inference failed, so a persistent error cannot pass as an empty game."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FailureTally:
    """Frames seen by a detector, how many failed and the first error (kept for the report)."""

    frames: int = 0
    failed: int = 0
    first_error: str | None = None

    def record(self, error: BaseException | None) -> bool:
        """Count one frame; return True when this is the first failure (log its traceback once)."""
        self.frames += 1
        if error is None:
            return False
        self.failed += 1
        if self.first_error is None:
            self.first_error = f"{type(error).__name__}: {error}"
            return True
        return False

    @property
    def ratio(self) -> float:
        return self.failed / self.frames if self.frames else 0.0

    def message(self) -> str:
        return (
            f"{self.failed} de {self.frames} fotogramas sin detección por fallo de inferencia "
            f"(primer error: {self.first_error})"
        )
