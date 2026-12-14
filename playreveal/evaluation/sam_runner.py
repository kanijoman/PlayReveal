"""Run SAM 3 (Hugging Face Transformers) with text prompts over a whole video.

Model boundary: heavy imports are lazy and nothing here is unit-tested with the
real weights (gated: accept the licence at huggingface.co/facebook/sam3 and run
`hf auth login`). The outputs are converted by preannotation.sam_frames_to_boxes.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from playreveal.evaluation.preannotation import SamFrame


def _read_rgb_frames(video_path: Path) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames could be read from {video_path}")
    return frames


def run_sam_video(
    video_path: Path, prompts: Sequence[str], *, model_id: str, device: str
) -> Iterator[SamFrame]:
    """Yield the objects SAM 3 tracks on every frame of *video_path*."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    try:
        model = Sam3VideoModel.from_pretrained(model_id)
        model.to(device=device, dtype=dtype)  # type: ignore[call-arg]  # wrapped .to() in transformers stubs
        processor = Sam3VideoProcessor.from_pretrained(model_id)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load {model_id}: accept its licence on Hugging Face and run "
            f"`hf auth login` ({exc})"
        ) from exc
    session = processor.init_video_session(
        video=_read_rgb_frames(video_path), inference_device=device,
        processing_device="cpu", video_storage_device="cpu", dtype=dtype,
    )
    processor.add_text_prompt(session, list(prompts))
    with torch.inference_mode():
        for output in model.propagate_in_video_iterator(session):
            post = processor.postprocess_outputs(session, output)
            yield SamFrame(
                frame_idx=int(output.frame_idx),
                object_ids=[int(i) for i in post["object_ids"].tolist()],
                boxes_xyxy=[tuple(b) for b in post["boxes"].float().tolist()],
                prompt_to_obj_ids={p: [int(i) for i in ids] for p, ids in post["prompt_to_obj_ids"].items()},
            )
