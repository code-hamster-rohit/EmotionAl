"""EmotionAl - Steering Engine (RepE-based activation steering via forward hooks)"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.core.model_loader import DEVICE

logger = logging.getLogger(__name__)


@dataclass
class SteeringSegment:
    start_token: int
    end_token: int
    blended_vector: torch.Tensor
    alpha: float = 1.5
    label: str = ""


@dataclass
class SteeringSchedule:
    segments: List[SteeringSegment] = field(default_factory=list)
    global_alpha: float = 0.8
    _dense_offset: Optional[torch.Tensor] = None

    def build_dense_offset(self, hidden_dim: int, smoothing_frames: int = 35) -> None:
        if not self.segments:
            self._dense_offset = torch.zeros(0, hidden_dim, device=DEVICE)
            return

        max_tokens = max(seg.end_token for seg in self.segments)
        offset = torch.zeros(max_tokens, hidden_dim, device=DEVICE)

        for seg in self.segments:
            start = max(0, seg.start_token)
            end = min(max_tokens, seg.end_token)
            if start < end:
                vec = seg.blended_vector.to(DEVICE) * seg.alpha
                offset[start:end] = vec

        # Tail-end protection: stop steering final 30 tokens to preserve EOS
        cutoff = max(0, max_tokens - 30)
        if cutoff < max_tokens:
            offset[cutoff:] = 0.0

        # Cross-fade transitions via average pooling
        if smoothing_frames > 1 and max_tokens > smoothing_frames:
            import torch.nn.functional as F
            offset_t = offset.unsqueeze(0).transpose(1, 2)
            padding = smoothing_frames // 2
            smoothed = F.avg_pool1d(offset_t, kernel_size=smoothing_frames, stride=1, padding=padding)
            smoothed = smoothed[..., :max_tokens]
            offset = smoothed.transpose(1, 2).squeeze(0)

        self._dense_offset = offset

    def get_vector_for_token(self, token_idx: int, hidden_dim: int) -> Optional[torch.Tensor]:
        if self._dense_offset is None:
            self.build_dense_offset(hidden_dim)
        if self._dense_offset is not None and token_idx < self._dense_offset.shape[0]:
            vec = self._dense_offset[token_idx]
            if vec.norm() > 1e-6:
                return vec
        return None

    def to_dense_tensor(self, seq_len: int, hidden_dim: int) -> torch.Tensor:
        if self._dense_offset is None:
            self.build_dense_offset(hidden_dim)
        offset = torch.zeros(1, seq_len, hidden_dim, device=DEVICE)
        if self._dense_offset is not None:
            copy_len = min(seq_len, self._dense_offset.shape[0])
            offset[0, :copy_len, :] = self._dense_offset[:copy_len, :]
        return offset


class SteeringHook:
    """Forward hook for activation steering on a decoder layer."""

    def __init__(self, target_layer: nn.Module,
                 schedule: Optional[SteeringSchedule] = None,
                 uniform_vector: Optional[torch.Tensor] = None,
                 uniform_alpha: float = 1.5, log_shapes: bool = True):
        self.target_layer = target_layer
        self.schedule = schedule
        self.uniform_vector = uniform_vector
        self.uniform_alpha = uniform_alpha
        self.log_shapes = log_shapes
        self._handle = None
        self._step_counter = 0
        self._logged_once = False

        if schedule is None and uniform_vector is None:
            raise ValueError("Provide `schedule` or `uniform_vector`.")

    def _hook_fn(self, module, input, output):
        if isinstance(output, tuple):
            hidden_states = output[0]
            rest = output[1:]
        else:
            hidden_states = output
            rest = None

        batch_size, seq_len, hidden_dim = hidden_states.shape

        if self.log_shapes and not self._logged_once:
            logger.info(f"[SteeringHook] shape: batch={batch_size}, "
                        f"seq={seq_len}, dim={hidden_dim}")
            self._logged_once = True

        if self.schedule is not None:
            if seq_len == 1:
                vec = self.schedule.get_vector_for_token(self._step_counter, hidden_dim)
                if vec is not None:
                    vec = vec.to(hidden_states.device, dtype=hidden_states.dtype).unsqueeze(0).unsqueeze(0)

                    orig_norm = hidden_states.norm(p=2, dim=-1, keepdim=True)
                    h_steered = hidden_states + vec
                    new_norm = h_steered.norm(p=2, dim=-1, keepdim=True)
                    max_norm = orig_norm * 1.15

                    exceeds = new_norm > max_norm
                    scale = max_norm / (new_norm + 1e-8)
                    hidden_states = torch.where(exceeds, hidden_states + vec * scale, h_steered)

                self._step_counter += 1
            else:
                # Prefill pass (text tokens) — skip steering
                pass

        elif self.uniform_vector is not None:
            if seq_len == 1:
                vec = self.uniform_vector.to(hidden_states.device, dtype=hidden_states.dtype)
                vec = self.uniform_alpha * vec.unsqueeze(0).unsqueeze(0)

                orig_norm = hidden_states.norm(p=2, dim=-1, keepdim=True)
                h_steered = hidden_states + vec
                new_norm = h_steered.norm(p=2, dim=-1, keepdim=True)
                max_norm = orig_norm * 1.15

                exceeds = new_norm > max_norm
                scale = max_norm / (new_norm + 1e-8)
                hidden_states = torch.where(exceeds, hidden_states + vec * scale, h_steered)
            else:
                pass

        if rest is not None:
            return (hidden_states,) + rest
        return hidden_states

    def attach(self):
        if self._handle is not None:
            self.detach()
        self._step_counter = 0
        self._logged_once = False
        self._handle = self.target_layer.register_forward_hook(self._hook_fn)
        logger.info("[SteeringHook] Attached.")
        return self

    def detach(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
            logger.info(f"[SteeringHook] Detached. Steps: {self._step_counter}")
        self._step_counter = 0

    def reset_step_counter(self):
        self._step_counter = 0
        self._logged_once = False

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *args):
        self.detach()
        return False


def build_schedule_from_segments(
    segment_defs: List[Dict],
    emotion_vectors: Dict[str, torch.Tensor],
    global_alpha: float = 1.5,
) -> SteeringSchedule:
    """Build SteeringSchedule from LLM-generated emotion schedule."""
    schedule = SteeringSchedule(global_alpha=global_alpha)

    for seg_def in segment_defs:
        start = seg_def["start_token"]
        end = seg_def["end_token"]
        emotions = seg_def.get("emotions", {})
        alpha = seg_def.get("alpha", None)
        if alpha is None:
            alpha = global_alpha

        blended = None
        for emo_name, weight in emotions.items():
            if emo_name not in emotion_vectors:
                logger.warning(f"Emotion '{emo_name}' not in vectors. Skip.")
                continue
            vec = emotion_vectors[emo_name]
            if blended is None:
                blended = torch.zeros(vec.shape[0], device=DEVICE)
            blended += weight * vec.to(DEVICE)

        if blended is None:
            continue

        label = "+".join(f"{n}:{w:.1f}" for n, w in emotions.items())
        schedule.segments.append(SteeringSegment(
            start_token=start, end_token=end,
            blended_vector=blended, alpha=alpha, label=label,
        ))
        logger.debug(f"Segment [{start}:{end}) -> {label} (a={alpha})")

    logger.info(f"Schedule: {len(schedule.segments)} segments built.")
    return schedule
