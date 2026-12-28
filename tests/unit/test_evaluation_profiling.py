"""Unit tests for the pipeline profiling helpers (playreveal/evaluation/profiling.py)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import pytest

from playreveal.evaluation.profiling import (
    CALIBRATION_STAGE,
    ClipProfile,
    GpuSampler,
    ProfileRun,
    PythonShare,
    StageTimer,
    Target,
    budget_verdict,
    instrument,
    profile_report,
    python_share,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestStageTimer:
    def test_a_timed_call_adds_its_duration_and_counts_even_when_it_raises(self) -> None:
        clock = _Clock()
        timer = StageTimer(clock=clock)

        def work(boom: bool) -> str:
            clock.advance(2.0)
            if boom:
                raise ValueError("x")
            return "ok"

        wrapped = timer.timed("detección", work)
        assert wrapped(False) == "ok"
        with pytest.raises(ValueError, match="x"):
            wrapped(True)
        assert timer.seconds == {"detección": 4.0} and timer.calls == {"detección": 2}

    def test_a_generator_is_charged_only_for_the_time_it_takes_to_produce_each_item(self) -> None:
        clock = _Clock()
        timer = StageTimer(clock=clock)

        def frames():
            for i in range(3):
                clock.advance(1.0)  # decoding a frame
                yield i

        consumed = []
        for item in timer.timed_iter("decodificación", frames)():
            clock.advance(10.0)  # the consumer's work between frames is not decoding
            consumed.append(item)
        assert consumed == [0, 1, 2]
        assert timer.seconds["decodificación"] == pytest.approx(3.0)
        assert timer.calls["decodificación"] == 3

    def test_a_stage_inside_another_is_charged_only_once_to_the_inner_one(self) -> None:
        """#189: following the camera asks for the frames, and with them for their decoding and detection."""
        clock = _Clock()
        timer = StageTimer(clock=clock)

        def decode():
            for i in range(3):
                clock.advance(1.0)
                yield i

        frames = timer.timed_iter("decodificación", decode)
        detect = timer.timed("detección", lambda: clock.advance(5.0))

        def follow() -> None:
            for _ in frames():
                detect()
                clock.advance(2.0)  # its own work

        timer.timed("cámara", follow)()
        assert timer.seconds == {"decodificación": 3.0, "detección": 15.0, "cámara": 6.0}
        assert timer.calls == {"decodificación": 3, "detección": 3, "cámara": 1}
        assert timer.covered == 24.0

    def test_two_stages_that_go_on_at_the_same_time_take_what_each_one_takes(self) -> None:
        """#61: they are not one inside the other. What the thread of the analysis has been in is only its own."""
        clock = _Clock()
        timer = StageTimer(clock=clock)

        def detect() -> None:
            clock.advance(5.0)

        def follow() -> None:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(timer.timed("detección", detect)).result()
            clock.advance(2.0)

        timer.timed("cámara", follow)()
        assert timer.seconds == {"detección": 5.0, "cámara": 7.0} and timer.covered == 7.0


class TestInstrument:
    def test_methods_are_wrapped_inside_the_block_and_restored_after_it(self) -> None:
        class Detector:
            def detect(self, value: int) -> int:
                return value * 2

        original = Detector.__dict__["detect"]
        timer = StageTimer(clock=_Clock())
        with instrument(timer, [Target(Detector, "detect", "detección")]):
            assert Detector().detect(4) == 8  # self and arguments still reach the real method
            assert timer.calls == {"detección": 1}
        assert Detector.__dict__["detect"] is original

    def test_a_function_of_a_module_is_wrapped_where_it_is_looked_up(self) -> None:
        module = ModuleType("stage")
        module.follow = original = lambda value: value + 1  # type: ignore[attr-defined]
        timer = StageTimer(clock=_Clock())
        with instrument(timer, [Target(module, "follow", "cámara")]):
            assert module.follow(1) == 2 and timer.calls == {"cámara": 1}
        assert module.follow is original

    def test_the_originals_come_back_when_the_block_raises(self) -> None:
        class Reader:
            def frames(self):
                yield 1

        original = Reader.__dict__["frames"]
        with pytest.raises(RuntimeError), instrument(StageTimer(clock=_Clock()),
                                                       [Target(Reader, "frames", "decodificación", generator=True)]):
            raise RuntimeError("boom")
        assert Reader.__dict__["frames"] is original


class TestPythonShare:
    def test_only_python_functions_count_as_python_and_builtins_are_native(self) -> None:
        stats = SimpleNamespace(stats={
            ("phase1.py", 10, "_execute"): (1, 1, 3.0, 9.0, {}),
            ("tracker.py", 5, "update"): (1, 1, 1.0, 2.0, {}),
            ("~", 0, "<built-in method torch.conv2d>"): (1, 1, 6.0, 6.0, {}),
        })
        share = python_share(stats, top_n=1)
        assert share == PythonShare(total_s=10.0, python_s=4.0, top=[("phase1.py:10 _execute", 3.0)])
        assert share.fraction == pytest.approx(0.4)
        assert share.max_speedup == pytest.approx(1 / 0.6)

    def test_an_empty_profile_is_zero_not_a_division_by_zero(self) -> None:
        share = python_share(SimpleNamespace(stats={}), top_n=3)
        assert share.fraction == 0.0 and share.max_speedup == 1.0


class TestBudget:
    @pytest.mark.parametrize(
        ("wall_s", "met", "minutes"),
        [(60.0, True, 24.0), (120.0, False, 48.0)],  # 3000 frames at 30 fps = 100 s of video, 40 min game
    )
    def test_the_game_must_be_processed_in_less_than_its_duration(self, wall_s: float, met: bool, minutes: float) -> None:
        verdict = budget_verdict(frames=3000, wall_s=wall_s, source_fps=30.0, target_factor=1.0, game_minutes=40.0)
        assert verdict.met is met
        assert verdict.projected_minutes == pytest.approx(minutes)
        assert verdict.realtime_factor == pytest.approx(100.0 / wall_s)


class TestGpuSampler:
    def test_it_collects_readings_while_running_and_stops_cleanly(self) -> None:
        readings = iter(range(1000))
        sampler = GpuSampler(read=lambda: float(next(readings)), interval_s=0.001)
        with sampler:
            time.sleep(0.05)
        count = len(sampler.samples)
        assert count >= 2
        time.sleep(0.02)
        assert len(sampler.samples) == count  # the thread is gone
        assert sampler.mean == pytest.approx(sum(sampler.samples) / count)

    def test_a_failing_reader_means_no_samples_instead_of_a_crash(self) -> None:
        def broken() -> float:
            raise OSError("no nvidia-smi")

        with GpuSampler(read=broken, interval_s=0.001) as sampler:
            time.sleep(0.01)
        assert sampler.samples == [] and sampler.mean is None


def _run(python: PythonShare | None, wall_s: float = 60.0, **more: float) -> ProfileRun:
    stages = {"decodificación": 10.0, "detección": 35.0, "carga del modelo": 3.0, **more}
    clip = ClipProfile(clip_id="c1", frames=3000, fps=30.0, wall_s=wall_s, stages=stages, covered_s=wall_s - 12.0)
    return ProfileRun(clips=[clip], gpu_util=[40.0, 80.0], vram_peak_alloc_mb=900.0, vram_peak_reserved_mb=1200.0,
                      python=python, environment={"GPU": "RTX 5070"})


class TestProfileReport:
    def _report(self, python: PythonShare | None) -> str:
        return profile_report(_run(python), date="2026-12-15", command="python scripts/profile_pipeline.py",
                              target_factor=1.0, game_minutes=40.0, python_alert=0.25)

    def test_it_lists_every_stage_with_the_remainder_and_the_budget_verdict(self) -> None:
        report = self._report(None)
        assert "decodificación" in report and "detección" in report
        assert "| resto (orquestador, registros, interpolación, otros) | 12,0 | 20,0 % | 4,00 |" in report
        # 3000 frames at 30 fps = 100 s of video in 57 s of steady state (60 s minus 3 s of model load)
        assert "**Cumple**" in report and "No cumple" not in report
        assert "1,75" in report and "22,8" in report
        assert "900" in report and "1200" in report and "RTX 5070" in report
        assert "python scripts/profile_pipeline.py" in report

    def test_what_is_done_once_a_match_is_left_out_of_the_steady_state_throughput(self) -> None:
        """#189: finding the court of a clip takes longer than the clip, and of a match, one minute and a half."""
        run = _run(None, wall_s=160.0, **{CALIBRATION_STAGE: 100.0})  # the same 57 s of steady state as above
        report = profile_report(run, date="", command="", target_factor=1.0, game_minutes=40.0, python_alert=0.25)
        assert "régimen estacionario" in report.lower() and "**Cumple**" in report
        assert "1,75" in report and "22,8" in report and "103,0 s" in report

    @pytest.mark.parametrize(("python_s", "opens"), [(3.0, True), (1.0, False)])
    def test_a_large_python_share_opens_the_language_evaluation_and_a_small_one_does_not(
        self, python_s: float, opens: bool
    ) -> None:
        report = self._report(PythonShare(total_s=10.0, python_s=python_s, top=[("a.py:1 f", python_s)]))
        assert ("evaluación de lenguaje" in report.lower() and "no se abre" not in report.lower()) is opens


def test_python_share_text_does_not_call_the_approved_threshold_a_proposal() -> None:
    from playreveal.evaluation.profiling import PythonShare, _python_section

    for fraction in (0.4, 0.1):
        share = PythonShare(total_s=10.0, python_s=10.0 * fraction, top=[("f", 1.0)])
        assert "propuesto" not in " ".join(_python_section(share, 0.25))
