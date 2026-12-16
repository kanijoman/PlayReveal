"""Run SAM 3 (Hugging Face Transformers) with text prompts over a whole video.

Model boundary: heavy imports are lazy and nothing here is unit-tested with the
real weights (gated: accept the licence at huggingface.co/facebook/sam3 and run
`hf auth login`). The outputs are converted by preannotation.sam_frames_to_boxes.

Memory: SAM's per-frame state grows with every processed frame (about 75 MiB per
frame on the GPU, 18 MiB with the state on the CPU, measured on the RTX 5070), so
the state lives on the CPU, PyTorch's share of the GPU and the number of tracked
objects are capped and the video runs in overlapping chunks, one fresh session
each, stitched by preannotation.stitch_chunks.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from playreveal.evaluation.preannotation import SamFrame, overlapping_chunks, stitch_chunks


def _iter_rgb_frames(video_path: Path) -> Iterator[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    n_read = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            n_read += 1
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    if n_read == 0:
        raise ValueError(f"no frames could be read from {video_path}")


def _load(model_id: str, device: str, vram_fraction: float = 1.0) -> tuple[Any, Any, Any]:
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if device.startswith("cuda") and vram_fraction < 1.0:
        index = torch.device(device).index
        torch.cuda.set_per_process_memory_fraction(
            vram_fraction, index if index is not None else torch.cuda.current_device())
    try:
        model = Sam3VideoModel.from_pretrained(model_id)
        model.to(device=device, dtype=dtype)  # type: ignore[call-arg]  # wrapped .to() in transformers stubs
        processor = Sam3VideoProcessor.from_pretrained(model_id)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load {model_id}: accept its licence on Hugging Face and run "
            f"`hf auth login` ({exc})"
        ) from exc
    return model, processor, dtype


def _run_session(model: Any, processor: Any, frames: list[np.ndarray], prompts: Sequence[str],
                 device: str, dtype: Any) -> Iterator[SamFrame]:
    """One SAM session over *frames* (local frame indices and object ids)."""
    import torch

    session = processor.init_video_session(
        video=frames, inference_device=device, inference_state_device="cpu",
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
    del session
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def run_sam_video(
    video_path: Path, prompts: Sequence[str], *, model_id: str, device: str,
    chunk_frames: int, stitch_iou: float, max_objects: int, vram_fraction: float,
    stitch_grace_frames: int = 0, person_prompts: frozenset[str] = frozenset(),
) -> Iterator[SamFrame]:
    """Yield the objects SAM 3 tracks on every frame of *video_path* (global ids)."""
    model, processor, dtype = _load(model_id, device, vram_fraction)
    model.max_num_objects = max_objects  # new detections beyond the cap keep the best scores
    chunks = (
        (start, _run_session(model, processor, frames, prompts, device, dtype))
        for start, frames in overlapping_chunks(_iter_rgb_frames(video_path), chunk_frames)
    )
    yield from stitch_chunks(chunks, iou_threshold=stitch_iou, grace_frames=stitch_grace_frames,
                           person_prompts=person_prompts)
