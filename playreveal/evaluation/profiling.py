"""Per-stage profiling of a pipeline run (issue #62): wall time, GPU, VRAM and Python share.

The stages are measured by wrapping the components' methods while a block runs
(`instrument`), so the pipeline's own code is untouched. A stage's time is the time inside
its calls, except for that of the stages those call in turn; the remainder up to the wall time is
the orchestrator and everything not wrapped.
The Python share comes from a separate `cProfile` pass: self time of functions written in
Python over the total self time (calls into native code show up as built-ins). cProfile
inflates the cost of Python calls, so the share is an upper estimate.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

MODEL_LOAD_STAGE, CALIBRATION_STAGE = "carga del modelo", "buscar la pista"
_ONCE_A_MATCH = (MODEL_LOAD_STAGE, CALIBRATION_STAGE)  # fixed costs, left out of the steady-state throughput
_END = object()  # of a generator
_REST = "resto (orquestador, registros, interpolación, otros)"


@dataclass
class StageTimer:
    """Accumulates seconds and calls per stage.

    Stages may go on in several threads at the same time: each takes what it takes, so all of them may add up to more than
    the clock on the wall. Those that use the GPU bring their results from it, so none leaves work there for another.
    """

    clock: Callable[[], float] = time.perf_counter
    seconds: dict[str, float] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    _inside: dict[int, float] = field(default_factory=dict, init=False)  # by thread: seconds of the stages called by the one running
    _thread: int = field(default_factory=threading.get_ident, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def covered(self) -> float:
        """Seconds that the thread where the timer was made has been in some stage."""
        return self._inside.get(self._thread, 0.0)

    @contextmanager
    def _charged(self, stage: str, calls: int = 1) -> Iterator[None]:
        """Charge the block to *stage*, except for the stages inside it."""
        thread = threading.get_ident()
        start, before = self.clock(), self._inside.get(thread, 0.0)
        self._inside[thread] = 0.0
        try:
            yield
        finally:
            took = self.clock() - start
            with self._lock:
                self.seconds[stage] = self.seconds.get(stage, 0.0) + took - self._inside[thread]
                self.calls[stage] = self.calls.get(stage, 0) + calls
            self._inside[thread] = before + took

    def timed(self, stage: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with self._charged(stage):
                return fn(*args, **kwargs)

        return wrapper

    def timed_iter(self, stage: str, gen_fn: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
        """Charge a generator only for the time it takes to produce each item, not the consumer's."""

        def wrapper(*args: Any, **kwargs: Any) -> Iterator[Any]:
            iterator = iter(gen_fn(*args, **kwargs))
            while True:
                with self._charged(stage, calls=0):
                    item = next(iterator, _END)
                if item is _END:
                    return
                self.calls[stage] += 1
                yield item

        return wrapper


@dataclass(frozen=True)
class Target:
    owner: type | ModuleType  # where the pipeline looks *attr* up
    attr: str
    stage: str
    generator: bool = False


@contextmanager
def instrument(timer: StageTimer, targets: Sequence[Target]) -> Iterator[None]:
    """Wrap each target method while the block runs; the originals are always restored."""
    saved: list[tuple[Target, bool, Any]] = []
    try:
        for target in targets:
            own = target.attr in target.owner.__dict__
            saved.append((target, own, target.owner.__dict__.get(target.attr)))
            fn = getattr(target.owner, target.attr)
            wrap = timer.timed_iter if target.generator else timer.timed
            setattr(target.owner, target.attr, wrap(target.stage, fn))
        yield
    finally:
        for target, own, original in reversed(saved):
            if own:
                setattr(target.owner, target.attr, original)
            else:
                delattr(target.owner, target.attr)


# --------------------------------------------------------------------------- GPU


def nvidia_smi_utilization() -> float:
    """GPU 0 utilisation (%) read with nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=True, timeout=5).stdout
    return float(out.strip().splitlines()[0])


class GpuSampler:
    """Background thread that reads the GPU utilisation every *interval_s* while a block runs."""

    def __init__(self, read: Callable[[], float] = nvidia_smi_utilization, interval_s: float = 0.5) -> None:
        self._read, self._interval = read, interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(float(self._read()))
            except (OSError, ValueError, subprocess.SubprocessError):
                return  # no nvidia-smi: no samples, not a crash
            self._stop.wait(self._interval)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    @property
    def mean(self) -> float | None:
        return sum(self.samples) / len(self.samples) if self.samples else None


# --------------------------------------------------------------------------- Python share


@dataclass(frozen=True)
class PythonShare:
    total_s: float
    python_s: float
    top: list[tuple[str, float]]

    @property
    def fraction(self) -> float:
        return self.python_s / self.total_s if self.total_s else 0.0

    @property
    def max_speedup(self) -> float:
        """Amdahl bound: the speed-up if every Python function were free."""
        return 1.0 / (1.0 - self.fraction) if self.fraction < 1.0 else float("inf")


def python_share(stats: Any, *, top_n: int = 8) -> PythonShare:
    """Python self time over total self time from a pstats.Stats (built-ins have file '~')."""
    rows = [(Path(file).name, line, name, tottime) for (file, line, name), (_, _, tottime, _, _) in stats.stats.items()]
    python = sorted(((f"{f}:{ln} {n}", t) for f, ln, n, t in rows if f != "~"), key=lambda item: -item[1])
    return PythonShare(total_s=sum(t for *_, t in rows), python_s=sum(t for _, t in python), top=python[:top_n])


# --------------------------------------------------------------------------- budget and report


@dataclass(frozen=True)
class BudgetVerdict:
    realtime_factor: float  # seconds of video processed per second of wall time
    target_factor: float
    projected_minutes: float  # wall time of a game of `game_minutes`

    @property
    def met(self) -> bool:
        return self.realtime_factor >= self.target_factor


def budget_verdict(*, frames: int, wall_s: float, source_fps: float, target_factor: float,
                   game_minutes: float) -> BudgetVerdict:
    factor = (frames / source_fps) / wall_s
    return BudgetVerdict(realtime_factor=factor, target_factor=target_factor,
                         projected_minutes=game_minutes / factor)


@dataclass(frozen=True)
class ClipProfile:
    clip_id: str
    frames: int
    fps: float
    wall_s: float
    stages: dict[str, float]
    covered_s: float  # of *wall_s*, those in which the thread of the analysis was in some stage


@dataclass(frozen=True)
class ProfileRun:
    clips: list[ClipProfile]
    gpu_util: list[float]
    vram_peak_alloc_mb: float | None
    vram_peak_reserved_mb: float | None
    python: PythonShare | None
    environment: dict[str, str]


def _num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _stage_table(run: ProfileRun) -> tuple[list[str], float, int]:
    wall = sum(c.wall_s for c in run.clips)
    frames = sum(c.frames for c in run.clips)
    totals: dict[str, float] = {}
    for clip in run.clips:
        for stage, seconds in clip.stages.items():
            totals[stage] = totals.get(stage, 0.0) + seconds
    totals[_REST] = wall - sum(c.covered_s for c in run.clips)
    rows = [f"| {stage} | {_num(s)} | {_num(100 * s / wall)} % | {_num(1000 * s / frames, 2)} |"
            for stage, s in sorted(totals.items(), key=lambda item: -item[1])]
    return rows, wall, frames


def _python_section(python: PythonShare | None, alert: float) -> list[str]:
    if python is None:
        return ["Cuota de Python: no medida en esta ejecución (`--sin-python`)."]
    lines = [f"- Cuota de Python (tiempo propio de funciones en Python sobre el total): **{_num(100 * python.fraction)} %**; "
             f"si fueran gratis, el rendimiento subiría como máximo ×{_num(python.max_speedup, 2)} (cota de Amdahl; "
             f"`cProfile` encarece las llamadas Python, así que es una cota alta).",
             "- Funciones Python con más tiempo propio: " + "; ".join(f"`{n}` {_num(t, 2)} s" for n, t in python.top)]
    if python.fraction >= alert:
        lines.append(f"- La cuota supera el umbral fijado ({_num(100 * alert, 0)} %): **se abre la evaluación de lenguaje** "
                     f"(Rust por PyO3 en el punto caliente, o C++ como ejecutor; DECISIONS).")
    else:
        lines.append(f"- La cuota queda por debajo del umbral fijado ({_num(100 * alert, 0)} %): **no se abre la evaluación "
                     f"de lenguaje**; el cuello de botella no es Python.")
    return lines


def profile_report(run: ProfileRun, *, date: str, command: str, target_factor: float, game_minutes: float,
                   python_alert: float) -> str:
    rows, wall, frames = _stage_table(run)
    video_s = sum(c.frames / c.fps for c in run.clips)
    once_s = sum(c.stages.get(stage, 0.0) for c in run.clips for stage in _ONCE_A_MATCH)
    verdict = budget_verdict(frames=frames, wall_s=wall - once_s, source_fps=frames / video_s,
                             target_factor=target_factor, game_minutes=game_minutes)
    gpu = (f"utilización media {_num(sum(run.gpu_util) / len(run.gpu_util), 0)} % "
           f"(máxima {_num(max(run.gpu_util), 0)} %, {len(run.gpu_util)} muestras)") if run.gpu_util \
        else "utilización no medida (sin `nvidia-smi`)"
    vram = (f"VRAM pico asignada {_num(run.vram_peak_alloc_mb or 0, 0)} MB, reservada {_num(run.vram_peak_reserved_mb or 0, 0)} MB"
            if run.vram_peak_alloc_mb is not None else "VRAM no medida (sin CUDA)")
    env = "\n".join(f"- {k}: {v}" for k, v in run.environment.items())
    clips = ", ".join(f"{c.clip_id} ({c.frames} fotogramas)" for c in run.clips)
    status = "**Cumple**" if verdict.met else "**No cumple**"
    return "\n".join([
        f"# Perfilado del pipeline por etapa ({date})", "",
        "Medición del pipeline actual (#62); se repite tras cada optimización para comparar. Informe generado por "
        "`scripts/profile_pipeline.py`.", "",
        "## Entorno", env, "",
        "## Presupuesto (fijado antes de medir)",
        f"Procesar un partido de {_num(game_minutes, 0)} min en menos de su duración: factor de tiempo real ≥ {_num(target_factor, 2)}.", "",
        f"## Resultado por etapa ({clips})", "",
        "| Etapa | Tiempo (s) | % del total | ms por fotograma |", "|---|---:|---:|---:|", *rows,
        f"| **Total** | {_num(wall)} | 100 % | {_num(1000 * wall / frames, 2)} |", "",
        "Leer, detectar y seguir la cámara van a la vez, cada cosa en su hilo (#61): los tiempos suman más que el total.", "",
        f"Régimen estacionario (sin lo que se hace una vez por partido, cargar el modelo y buscar la pista, "
        f"{_num(once_s)} s): factor de tiempo real **{_num(verdict.realtime_factor, 2)}**; un partido de "
        f"{_num(game_minutes, 0)} min tardaría **{_num(verdict.projected_minutes)} min**. {status} el presupuesto.", "",
        "## GPU", f"- {gpu}", f"- {vram}", "",
        "## Python", *_python_section(run.python, python_alert), "",
        "## Reproducir", "```powershell", command, "```", "",
    ])
