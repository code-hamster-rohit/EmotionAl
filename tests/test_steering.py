"""
EmotionAl - Steering Integrity Unit Tests
============================================
Tests that verify the mathematical correctness of the steering engine
without requiring GPU or model weights (uses mock tensors).

Test Cases:
  1. Alpha=0 passthrough: output must be bit-identical to unsteered input.
  2. Blend midpoint: 0.5*Happy + 0.5*Sad == exact midpoint vector.
  3. Unit normalization invariant: blended vectors preserve expected norms.
  4. Schedule coverage: temporal segments cover the full sequence.
  5. Running mean convergence: Welford's algorithm matches torch.mean().
  6. Frame conversion round-trip: seconds -> frame -> seconds is stable.
"""

import math
import sys
import unittest
from unittest.mock import MagicMock

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Ensure src is importable
# ---------------------------------------------------------------------------
sys.path.insert(0, ".")

from src.core.steerer import (
    SteeringHook,
    SteeringSchedule,
    SteeringSegment,
    build_schedule_from_segments,
)
from src.core.analyzer import VectorManager
from src.core.extractor import RunningMean
from src.utils.audio_processing import (
    seconds_to_frame,
    frame_to_seconds,
    validate_schedule_coverage,
    FRAME_RATE_HZ,
)


# ============================================================================
# Helpers
# ============================================================================
class DummyLayer(nn.Module):
    """Minimal nn.Module that returns a hidden state tensor."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> tuple:
        # Simulate decoder layer output: (hidden_states, attention, ...)
        return (x, None)


def make_dummy_vectors(hidden_dim: int = 64):
    """Create deterministic, unit-normalised emotion vectors for testing."""
    torch.manual_seed(42)
    vecs = {}
    for name in ["happy", "sad", "angry", "surprise", "neutral"]:
        v = torch.randn(hidden_dim)
        v = v / v.norm()  # L2 normalise
        vecs[name] = v
    return vecs


# ============================================================================
# Test: Alpha=0 Passthrough (bit-identical)
# ============================================================================
class TestAlphaZeroPassthrough(unittest.TestCase):
    """When alpha=0, steered output must be bit-identical to the original."""

    def test_uniform_alpha_zero(self):
        """Uniform mode with alpha=0 should not modify hidden states."""
        hidden_dim = 64
        layer = DummyLayer(hidden_dim)
        vec = torch.randn(hidden_dim)

        hook = SteeringHook(
            target_layer=layer,
            uniform_vector=vec,
            uniform_alpha=0.0,  # <-- zero alpha
        )

        # Input tensor
        x = torch.randn(1, 10, hidden_dim)  # [batch=1, seq=10, dim=64]

        # Run without hook (baseline)
        baseline_out = layer(x)
        baseline_h = baseline_out[0].clone()

        # Run with hook
        hook.attach()
        hooked_out = layer(x)
        hooked_h = hooked_out[0]
        hook.detach()

        # Must be BIT-IDENTICAL
        self.assertTrue(
            torch.equal(baseline_h, hooked_h),
            f"Alpha=0 should produce bit-identical output.\n"
            f"Max diff: {(baseline_h - hooked_h).abs().max().item()}"
        )

    def test_temporal_alpha_zero(self):
        """Temporal mode with alpha=0 across all segments."""
        hidden_dim = 64
        layer = DummyLayer(hidden_dim)
        vec = torch.randn(hidden_dim)

        schedule = SteeringSchedule(segments=[
            SteeringSegment(
                start_token=0, end_token=10,
                blended_vector=vec, alpha=0.0,
            )
        ])

        hook = SteeringHook(target_layer=layer, schedule=schedule)

        x = torch.randn(1, 10, hidden_dim)
        baseline_h = layer(x)[0].clone()

        hook.attach()
        hooked_h = layer(x)[0]
        hook.detach()

        self.assertTrue(
            torch.equal(baseline_h, hooked_h),
            "Temporal alpha=0 should produce bit-identical output."
        )


# ============================================================================
# Test: Multi-Emotion Blend Midpoint
# ============================================================================
class TestBlendMidpoint(unittest.TestCase):
    """0.5*Happy + 0.5*Sad must equal the exact arithmetic midpoint."""

    def test_equal_blend_is_midpoint(self):
        vecs = make_dummy_vectors(hidden_dim=128)

        # Manual midpoint
        expected = 0.5 * vecs["happy"] + 0.5 * vecs["sad"]

        # Via VectorManager
        vm = VectorManager.__new__(VectorManager)
        vm.vectors = vecs
        vm.vector_dir = None
        blended = vm.get_blended_vector({"happy": 0.5, "sad": 0.5})

        self.assertTrue(
            torch.allclose(blended, expected, atol=1e-6),
            f"Blend should be exact midpoint.\n"
            f"Max diff: {(blended - expected).abs().max().item()}"
        )

    def test_single_emotion_identity(self):
        """Blending with a single emotion at weight 1.0 returns the vector itself."""
        vecs = make_dummy_vectors(hidden_dim=128)

        vm = VectorManager.__new__(VectorManager)
        vm.vectors = vecs
        vm.vector_dir = None
        blended = vm.get_blended_vector({"angry": 1.0})

        self.assertTrue(
            torch.allclose(blended, vecs["angry"], atol=1e-6),
            "Single emotion blend should return the original vector."
        )

    def test_blend_linearity(self):
        """Verify that blending is truly linear: a*v1 + b*v2."""
        vecs = make_dummy_vectors(hidden_dim=128)
        a, b = 0.7, 0.3

        expected = a * vecs["angry"] + b * vecs["surprise"]

        vm = VectorManager.__new__(VectorManager)
        vm.vectors = vecs
        vm.vector_dir = None
        blended = vm.get_blended_vector({"angry": a, "surprise": b})

        self.assertTrue(
            torch.allclose(blended, expected, atol=1e-6),
            "Blending must be strictly linear."
        )


# ============================================================================
# Test: Running Mean (Welford's Algorithm)
# ============================================================================
class TestRunningMean(unittest.TestCase):
    """Verify that the streaming RunningMean matches torch.mean()."""

    def test_convergence(self):
        """RunningMean of N random vectors must match torch.stack().mean()."""
        torch.manual_seed(123)
        N, D = 100, 256
        samples = [torch.randn(D) for _ in range(N)]

        # Ground truth
        gt_mean = torch.stack(samples).mean(dim=0)

        # Running mean
        rm = RunningMean()
        for s in samples:
            rm.update(s)

        result = rm.get()
        self.assertTrue(
            torch.allclose(result, gt_mean, atol=1e-5),
            f"Running mean diverged. Max diff: {(result - gt_mean).abs().max().item()}"
        )

    def test_single_sample(self):
        """RunningMean of a single sample returns that sample."""
        x = torch.randn(64)
        rm = RunningMean()
        rm.update(x)
        self.assertTrue(torch.allclose(rm.get(), x.float(), atol=1e-6))

    def test_empty_raises(self):
        """Getting mean with no samples should raise ValueError."""
        rm = RunningMean()
        with self.assertRaises(ValueError):
            rm.get()


# ============================================================================
# Test: Frame Conversion Round-Trip
# ============================================================================
class TestFrameConversion(unittest.TestCase):
    """Seconds → frame → seconds must be stable (no cumulative drift)."""

    def test_round_trip_stability(self):
        """Convert seconds → frame → seconds and verify bounded error."""
        test_times = [0.0, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]

        for t in test_times:
            frame = seconds_to_frame(t)
            t_back = frame_to_seconds(frame)
            error = abs(t - t_back)
            max_error = 1.0 / FRAME_RATE_HZ  # One frame period

            self.assertLessEqual(
                error, max_error,
                f"Round-trip error {error:.6f}s exceeds one frame period "
                f"({max_error:.6f}s) at t={t}s"
            )

    def test_zero_seconds(self):
        self.assertEqual(seconds_to_frame(0.0), 0)

    def test_frame_rate_is_86hz(self):
        """Verify the hardcoded frame rate for parler-tts-mini-v1."""
        self.assertAlmostEqual(FRAME_RATE_HZ, 86.13, places=2)

    def test_one_second_gives_86_frames(self):
        """1 second of audio should map to ~86 frames."""
        frame = seconds_to_frame(1.0)
        self.assertEqual(frame, 86)


# ============================================================================
# Test: Schedule Coverage Validation (Drift Guard)
# ============================================================================
class TestScheduleCoverage(unittest.TestCase):
    """Validate that the drift guard catches gaps and overlaps."""

    def test_clean_schedule(self):
        """Contiguous schedule with no gaps should return no warnings."""
        schedule = [
            {"start_token": 0, "end_token": 100},
            {"start_token": 100, "end_token": 200},
            {"start_token": 200, "end_token": 300},
        ]
        warnings = validate_schedule_coverage(schedule, total_frames=300)
        self.assertEqual(len(warnings), 0, f"Unexpected warnings: {warnings}")

    def test_gap_detected(self):
        """A gap between segments should produce a warning."""
        schedule = [
            {"start_token": 0, "end_token": 100},
            {"start_token": 110, "end_token": 200},  # 10-frame gap
        ]
        warnings = validate_schedule_coverage(schedule, tolerance_frames=2)
        self.assertTrue(any("GAP" in w for w in warnings))

    def test_overlap_detected(self):
        """Overlapping segments should produce a warning."""
        schedule = [
            {"start_token": 0, "end_token": 110},
            {"start_token": 100, "end_token": 200},  # 10-frame overlap
        ]
        warnings = validate_schedule_coverage(schedule, tolerance_frames=2)
        self.assertTrue(any("OVERLAP" in w for w in warnings))


# ============================================================================
# Test: Context Manager Safety
# ============================================================================
class TestContextManager(unittest.TestCase):
    """Verify SteeringHook context manager properly cleans up."""

    def test_hook_removed_on_exit(self):
        """Hook handle must be None after exiting context manager."""
        layer = DummyLayer(64)
        vec = torch.randn(64)

        with SteeringHook(layer, uniform_vector=vec) as hook:
            self.assertIsNotNone(hook._handle)

        # After exit
        self.assertIsNone(hook._handle)

    def test_hook_removed_on_exception(self):
        """Hook must be cleaned up even if an exception occurs."""
        layer = DummyLayer(64)
        vec = torch.randn(64)

        try:
            with SteeringHook(layer, uniform_vector=vec) as hook:
                raise RuntimeError("Simulated failure")
        except RuntimeError:
            pass

        self.assertIsNone(hook._handle)


# ============================================================================
# Test: build_schedule_from_segments
# ============================================================================
class TestBuildSchedule(unittest.TestCase):
    """Test the schedule builder from LLM-style segment definitions."""

    def test_basic_build(self):
        vecs = make_dummy_vectors(64)
        seg_defs = [
            {"start_token": 0, "end_token": 50, "emotions": {"happy": 1.0}},
            {"start_token": 50, "end_token": 100, "emotions": {"angry": 0.7, "sad": 0.3}},
        ]

        schedule = build_schedule_from_segments(seg_defs, vecs, global_alpha=2.0)
        self.assertEqual(len(schedule.segments), 2)
        self.assertEqual(schedule.segments[0].start_token, 0)
        self.assertEqual(schedule.segments[0].end_token, 50)

    def test_missing_emotion_skipped(self):
        """Segments with unknown emotions should still build (with warning)."""
        vecs = make_dummy_vectors(64)
        seg_defs = [
            {"start_token": 0, "end_token": 50, "emotions": {"nonexistent": 1.0}},
        ]

        schedule = build_schedule_from_segments(seg_defs, vecs)
        # No valid vectors → segment should be skipped
        self.assertEqual(len(schedule.segments), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
