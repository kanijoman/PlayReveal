"""Diagnostic script: trace _extract_colors_with_detection step by step.

Run from project root:
  .venv\\Scripts\\python.exe scripts/diagnose_colors.py

Prints a detailed trace of video metadata, Roboflow API calls, HSV values,
and final cluster centres to help identify why extraction produces wrong colours.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)

try:
    from dotenv import load_dotenv  # type: ignore[import-untyped]

    load_dotenv()
except ImportError:
    pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402

VIDEO_PATH = Path(
    r"C:\Users\Manuel Herman\Videos"
    r"\vlc-record-2026-04-08-15h28m51s-LIGA FEMENINA 2. JORNADA 23. GIJÓN - CORUÑA-.ts"
)


def _guess_color(h: float, s: float, v: float) -> str:
    if v < 80:
        return "BLACK"
    if s < 50 and v > 160:
        return "WHITE"
    if (h < 15 or h > 165) and s > 80:
        return "RED"
    return f"other  H={h:.0f} S={s:.0f} V={v:.0f}"


# ── Step 1: Video metadata ─────────────────────────────────────────────────────

def step1_video_metadata() -> tuple[float, int, int, int]:
    print("\n" + "=" * 60)
    print("STEP 1 — Video metadata via cv2")
    print("=" * 60)
    if not VIDEO_PATH.exists():
        print(f"ERROR: file not found: {VIDEO_PATH}")
        sys.exit(1)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = cap.read()
    cap.release()

    print(f"  fps={fps}  total_frames={total}  size={w}x{h}")
    print(f"  First frame read: ok={ok}  shape={frame.shape if ok else 'N/A'}")

    if total == 0:
        print(
            "  WARNING: total_frames=0 — .ts container does not expose frame count.\n"
            "           frame_indices set will be EMPTY → every frame is skipped!\n"
            "           → Roboflow never called → 0 samples → blind pixel fallback"
        )

    return fps, total, w, h


# ── Step 2: Single-frame Roboflow inference ────────────────────────────────────

def step2_roboflow_detection(sample_bgr: np.ndarray) -> object:
    print("\n" + "=" * 60)
    print("STEP 2 — Roboflow inference on one frame (exceptions NOT suppressed)")
    print("=" * 60)

    model_id = os.getenv("ROBOFLOW_MODEL_ID", "basketball-players-fy4c2-vfsuv/7")
    api_key = os.getenv("ROBOFLOW_API_KEY", "")
    print(f"  model_id={model_id}")
    print(f"  api_key present: {bool(api_key)} (length {len(api_key)})")

    from playreveal.detection.detector import RoboflowPlayerDetector
    from playreveal.ingestion.preprocessor import FramePreprocessor
    from playreveal.ingestion.video_reader import VideoFrame

    vframe = VideoFrame(index=0, timestamp_ms=0.0, bgr=sample_bgr)
    preprocessor = FramePreprocessor()
    processed = preprocessor.process(vframe)

    print(f"  Original:  {sample_bgr.shape[1]}x{sample_bgr.shape[0]}")
    print(f"  Resized:   {processed.bgr_resized.shape[1]}x{processed.bgr_resized.shape[0]}")
    print(f"  scale_x={processed.scale_x:.3f}  scale_y={processed.scale_y:.3f}")

    detector = RoboflowPlayerDetector(
        model_id=model_id,
        api_key=api_key,
        confidence_threshold=0.3,
    )

    try:
        batch = detector._run_inference(processed)
        n_players = len(batch.players())
        n_refs = len(batch.referees())
        print(f"  Detections: {len(batch.detections)}  players={n_players}  referees={n_refs}")
        for d in batch.detections[:10]:
            print(
                f"    {d.detection_class.value}  conf={d.confidence:.2f}"
                f"  bbox=({d.bbox.x_min:.0f},{d.bbox.y_min:.0f}"
                f"→{d.bbox.x_max:.0f},{d.bbox.y_max:.0f})"
                f"  w={d.bbox.width:.0f}  h={d.bbox.height:.0f}"
            )
        return batch
    except Exception as exc:
        print(f"  ERROR during Roboflow inference: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()
        return None


# ── Step 3: HSV extraction from detected players ───────────────────────────────

def step3_hsv_extraction(sample_bgr: np.ndarray, batch: object) -> None:
    print("\n" + "=" * 60)
    print("STEP 3 — HSV extraction from detected players")
    print("=" * 60)

    if batch is None:
        print("  SKIP — no batch from step 2")
        return

    from playreveal.identification.color_extractor import JerseyColorExtractor
    from playreveal.ingestion.video_reader import VideoFrame

    vframe = VideoFrame(index=0, timestamp_ms=0.0, bgr=sample_bgr)
    extractor = JerseyColorExtractor()

    players = batch.players() + batch.referees()  # type: ignore[union-attr]
    samples = extractor.extract_batch(vframe, players)
    print(f"  {len(players)} detections → {len(samples)} colour samples")
    for s in samples:
        h, sv, v = s.color.h_mean, s.color.s_mean, s.color.v_mean
        guess = _guess_color(h, sv, v)
        print(f"    H={h:6.1f}  S={sv:6.1f}  V={v:6.1f}  → {guess}")


# ── Step 4: Full extraction with small sample count ────────────────────────────

def step4_full_extraction() -> None:
    print("\n" + "=" * 60)
    print("STEP 4 — Full _extract_colors_with_detection (10 frames)")
    print("=" * 60)

    from playreveal.api.routers.teams import _extract_colors_with_detection
    from playreveal.config import Phase1Config

    model_id = os.getenv("ROBOFLOW_MODEL_ID", "basketball-players-fy4c2-vfsuv/7")
    cfg = Phase1Config(
        roboflow_model_id=model_id,
        color_sample_frames=10,
        n_team_clusters=3,
    )
    print(f"  roboflow_model_id={cfg.roboflow_model_id}")

    progress_log: list[float] = []

    try:
        result = _extract_colors_with_detection(
            video_path=str(VIDEO_PATH),
            cfg=cfg,
            progress_cb=lambda pct: progress_log.append(pct),
        )
        print(f"  Progress callbacks: {progress_log}")
        print(f"  Cluster centres ({len(result)}):")
        for i, hsv in enumerate(result):
            h, s, v = hsv
            guess = _guess_color(h, s, v)
            print(f"    Cluster {i}: H={h:.1f}  S={s:.1f}  V={v:.1f}  → {guess}")
    except Exception as exc:
        print(f"  ERROR: {type(exc).__name__}: {exc}")
        import traceback
        traceback.print_exc()


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fps, total, w, h = step1_video_metadata()

    # Read sample frame near 1-minute mark.
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    cap.set(cv2.CAP_PROP_POS_MSEC, 60_000)
    ok, sample_bgr = cap.read()
    cap.release()
    if not ok:
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        ok, sample_bgr = cap.read()
        cap.release()

    if not ok or sample_bgr is None:
        print("ERROR: could not read any frame from the video")
        sys.exit(1)

    print(f"\n  Sample frame shape: {sample_bgr.shape}")

    batch = step2_roboflow_detection(sample_bgr)
    step3_hsv_extraction(sample_bgr, batch)
    step4_full_extraction()

    print("\nDiagnosis complete.")
