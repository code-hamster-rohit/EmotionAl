"""Integration test — exercises the full pipeline logic with mock data."""
import sys
sys.path.insert(0, ".")

import torch
from src.core.steerer import SteeringHook, build_schedule_from_segments
from src.core.analyzer import VectorManager
from src.utils.audio_processing import (
    FRAME_RATE_HZ,
    map_emotion_schedule_to_tokens,
    validate_schedule_coverage,
    seconds_to_frame,
)

print(f"1. Frame rate: {FRAME_RATE_HZ} Hz")
print(f"   1s -> {seconds_to_frame(1.0)} frames")

# Load vectors
vm = VectorManager("data/vectors")
vecs = vm.load_all()
print(f"2. Loaded vectors: {list(vecs.keys())}")

# Blend test
blended = vm.get_blended_vector({"happy": 0.5, "sad": 0.5})
print(f"3. Blend happy:0.5 + sad:0.5 -> norm={blended.norm().item():.4f}")

# LLM schedule -> token schedule
schedule_json = [
    {"start": 0.0, "end": 2.5, "emotions": {"happy": 1.0}},
    {"start": 2.5, "end": 5.0, "emotions": {"angry": 0.8, "surprise": 0.2}},
]
token_sched = map_emotion_schedule_to_tokens(schedule_json, 44100, 513)
print(f"4. Token schedule:")
for seg in token_sched:
    print(f"   [{seg['start_token']}-{seg['end_token']}) {seg['emotions']}")

# Drift guard
warnings = validate_schedule_coverage(token_sched)
print(f"5. Drift guard: {len(warnings)} warnings")

# Build steering schedule
sched = build_schedule_from_segments(token_sched, vecs, global_alpha=1.5)
print(f"6. SteeringSchedule: {len(sched.segments)} segments")

# Hook test with mock layer
layer = torch.nn.Linear(1024, 1024)
x = torch.randn(1, 20, 1024)

# Baseline (no hook)
baseline = layer(x)

# Alpha=0 test (should be identical)
zero_sched = build_schedule_from_segments(
    [{"start_token": 0, "end_token": 20, "emotions": {"happy": 1.0}, "alpha": 0.0}],
    vecs, global_alpha=0.0,
)
with SteeringHook(layer, schedule=zero_sched, log_shapes=False) as hook:
    zero_out = layer(x)

assert torch.equal(baseline, zero_out), "Alpha=0 failed bit-identical check!"
print("7. Alpha=0 bit-identical: PASS")

# Steered output
with SteeringHook(layer, schedule=sched, log_shapes=False) as hook:
    steered = layer(x)

diff = (steered - baseline).abs().mean().item()
print(f"8. Steered diff from baseline: {diff:.6f} (should be > 0)")
assert diff > 0, "Steering had no effect!"
print("9. Steering effect detected: PASS")

# Visualizer import test
from src.utils.visualizer import plot_steering_schedule, plot_latent_trajectory
print("10. Visualizer imports: PASS")

print("\n=== ALL INTEGRATION TESTS PASSED ===")
