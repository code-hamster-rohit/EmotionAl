"""EmotionAl - Audio Processing & Temporal Alignment"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CODEC_SAMPLE_RATE: int = 44100
FRAME_RATE_HZ: float = 86.13
CODEC_TOTAL_STRIDE: int = 512


def seconds_to_frame(
    time_seconds: float,
    frame_rate: float = FRAME_RATE_HZ,
) -> int:
    """Convert a timestamp (seconds) to a Parler-TTS frame index."""
    frame_idx = round(time_seconds * frame_rate)
    return max(0, frame_idx)


def frame_to_seconds(
    frame_idx: int,
    frame_rate: float = FRAME_RATE_HZ,
) -> float:
    """Convert a frame index back to seconds."""
    return frame_idx / frame_rate


def seconds_to_token_index(
    time_seconds: float,
    codec_sample_rate: int = CODEC_SAMPLE_RATE,
    hop_length: int = CODEC_TOTAL_STRIDE,
) -> int:
    return seconds_to_frame(time_seconds, codec_sample_rate / hop_length)


def token_index_to_seconds(
    token_idx: int,
    codec_sample_rate: int = CODEC_SAMPLE_RATE,
    hop_length: int = CODEC_TOTAL_STRIDE,
) -> float:
    return frame_to_seconds(token_idx, codec_sample_rate / hop_length)


def map_whisper_segments_to_frames(
    whisper_segments: List[Dict],
    frame_rate: float = FRAME_RATE_HZ,
) -> List[Dict]:
    """Map Whisper word timestamps to Parler-TTS frame indices."""
    mapped = []
    for seg in whisper_segments:
        st = seconds_to_frame(seg["start"], frame_rate)
        et = seconds_to_frame(seg["end"], frame_rate)
        mapped.append({**seg, "start_token": st, "end_token": et})
        logger.debug(f"'{seg.get('word', '?')}': [{seg['start']:.3f}s, {seg['end']:.3f}s] -> frames [{st}, {et})")
    return mapped


map_whisper_segments_to_tokens = map_whisper_segments_to_frames


def map_emotion_schedule_to_tokens(
    emotion_schedule: List[Dict],
    codec_sample_rate: int = CODEC_SAMPLE_RATE,
    hop_length: int = CODEC_TOTAL_STRIDE,
) -> List[Dict]:
    """Convert LLM emotion schedule from seconds to frame indices."""
    frame_rate = codec_sample_rate / hop_length
    result = []
    for seg in emotion_schedule:
        st = seconds_to_frame(seg["start"], frame_rate)
        st = st + 2  # Buffer of 2 frames
        
        et = seconds_to_frame(seg["end"], frame_rate)
        et = max(st + 1, et)

        result.append({
            "start_token": st,
            "end_token": et,
            "emotions": seg.get("emotions", {}),
            "alpha": seg.get("alpha", None),
        })
        logger.debug(f"Schedule: [{seg['start']:.2f}s-{seg['end']:.2f}s] -> [{st}-{et})")
    return result


def validate_schedule_coverage(
    token_schedule: List[Dict],
    total_frames: Optional[int] = None,
    tolerance_frames: int = 2,
) -> List[str]:
    """Check for gaps or overlaps in the token-level emotion schedule."""
    warnings = []
    if not token_schedule:
        return ["Empty schedule."]

    sorted_segs = sorted(token_schedule, key=lambda s: s["start_token"])

    for i in range(len(sorted_segs) - 1):
        curr_end = sorted_segs[i]["end_token"]
        next_start = sorted_segs[i + 1]["start_token"]
        gap = next_start - curr_end

        if gap > tolerance_frames:
            warnings.append(f"GAP of {gap} frames between segment {i} and segment {i+1}.")
        elif gap < -tolerance_frames:
            warnings.append(f"OVERLAP of {abs(gap)} frames between segment {i} and segment {i+1}.")

    if total_frames is not None:
        first_start = sorted_segs[0]["start_token"]
        last_end = sorted_segs[-1]["end_token"]
        if first_start > tolerance_frames:
            warnings.append(f"Schedule starts at frame {first_start}, leaving {first_start} initial frames unsteered.")
        if last_end < total_frames - tolerance_frames:
            warnings.append(f"Schedule ends at frame {last_end} but audio has {total_frames} frames.")

    if warnings:
        for w in warnings:
            logger.warning(f"[DriftGuard] {w}")
    else:
        logger.info("[DriftGuard] Schedule coverage OK.")

    return warnings


def compute_token_rate(
    codec_sample_rate: int = CODEC_SAMPLE_RATE,
    hop_length: int = CODEC_TOTAL_STRIDE,
) -> float:
    rate = codec_sample_rate / hop_length
    logger.info(f"Frame rate: {rate:.2f} Hz")
    return rate


def estimate_total_tokens(
    duration_seconds: float,
    codec_sample_rate: int = CODEC_SAMPLE_RATE,
    hop_length: int = CODEC_TOTAL_STRIDE,
) -> int:
    return seconds_to_frame(duration_seconds, codec_sample_rate / hop_length)
