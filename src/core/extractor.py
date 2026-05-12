"""EmotionAl - Streaming Vector Extractor"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import torch
import torchaudio
from tqdm import tqdm

from src.core.model_loader import (
    DEVICE, load_config, load_parler_tts, get_decoder_layer,
)

logger = logging.getLogger(__name__)

EMOTIONS = ["Happy", "Sad", "Angry", "Surprise"]
HF_LABEL_MAP = {0: "Neutral", 1: "Happy", 2: "Sad", 3: "Angry", 4: "Surprise"}


class RunningMean:
    """O(1) memory online mean via Welford's algorithm."""

    def __init__(self):
        self.mean: Optional[torch.Tensor] = None
        self.count: int = 0

    def update(self, x: torch.Tensor) -> None:
        self.count += 1
        if self.mean is None:
            self.mean = x.clone().to(dtype=torch.float64)
        else:
            delta = x.to(dtype=torch.float64) - self.mean
            self.mean += delta / self.count

    def get(self) -> torch.Tensor:
        if self.mean is None or self.count == 0:
            raise ValueError("No samples accumulated.")
        return self.mean.to(dtype=torch.float32)

    @property
    def memory_bytes(self) -> int:
        return self.mean.nelement() * self.mean.element_size() if self.mean else 0


def extract_hidden_states(
    waveform: torch.Tensor, model, target_layer_idx: int,
) -> Optional[torch.Tensor]:
    """Extract mean-pooled hidden states from the target decoder layer."""
    captured: List[torch.Tensor] = []

    def hook_fn(module, inp, out):
        h = out[0].detach() if isinstance(out, tuple) else out.detach()
        captured.append(h)

    layer = get_decoder_layer(model, target_layer_idx)
    handle = layer.register_forward_hook(hook_fn)

    try:
        with torch.no_grad():
            enc = model.audio_encoder.encode(waveform.unsqueeze(0))
            codes = enc.audio_codes if hasattr(enc, "audio_codes") else enc[0]
            model.decoder(
                input_ids=codes.squeeze(0)[:1, :],
                encoder_hidden_states=None,
                use_cache=False,
            )
    except Exception as e:
        logger.warning(f"Forward pass failed: {e}")
        return None
    finally:
        handle.remove()

    if not captured:
        return None
    return captured[0].mean(dim=[0, 1])


def _load_wav(path: Path, sr: int) -> Optional[torch.Tensor]:
    """Load WAV, resample, ensure mono."""
    try:
        wav, orig_sr = torchaudio.load(str(path))
        if orig_sr != sr:
            wav = torchaudio.transforms.Resample(orig_sr, sr)(wav)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        return wav
    except Exception as e:
        logger.warning(f"Load failed {path}: {e}")
        return None


def local_pair_generator(
    esd_root: Path, emotion: str, max_pairs: int = 50, sample_rate: int = 24000,
) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """Yield (neutral, emotional) waveform pairs from local ESD."""
    count = 0
    for spk in sorted(esd_root.iterdir()):
        if not spk.is_dir():
            continue
        neu_dir, emo_dir = spk / "Neutral", spk / emotion
        if not neu_dir.exists() or not emo_dir.exists():
            continue
        neu_files = {f.stem: f for f in neu_dir.glob("*.wav")}
        emo_files = {f.stem: f for f in emo_dir.glob("*.wav")}
        for stem in sorted(neu_files):
            if stem not in emo_files:
                continue
            n = _load_wav(neu_files[stem], sample_rate)
            e = _load_wav(emo_files[stem], sample_rate)
            if n is not None and e is not None:
                yield n.to(DEVICE), e.to(DEVICE)
                count += 1
                if count >= max_pairs:
                    return


def streaming_hf_generator(
    dataset_name: str, emotion: str, max_pairs: int = 50,
    sample_rate: int = 24000, split: str = "train",
) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """Yield pairs from HF dataset with streaming=True."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    ds = load_dataset(dataset_name, split=split, streaming=True)
    emo_id = next((k for k, v in HF_LABEL_MAP.items() if v.lower() == emotion.lower()), None)
    neu_id = next((k for k, v in HF_LABEL_MAP.items() if v.lower() == "neutral"), None)

    neu_buf, emo_buf = [], []
    yielded = 0

    for sample in ds:
        if yielded >= max_pairs:
            break
        audio = sample.get("audio", {})
        arr, sr = audio.get("array"), audio.get("sampling_rate", sample_rate)
        label = sample.get("emotion", sample.get("label"))
        if arr is None:
            continue

        wav = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
        if sr != sample_rate:
            wav = torchaudio.transforms.Resample(sr, sample_rate)(wav)
        wav = wav.to(DEVICE)

        is_neu = label == neu_id or (isinstance(label, str) and label.lower() == "neutral")
        is_emo = label == emo_id or (isinstance(label, str) and label.lower() == emotion.lower())
        if is_neu:
            neu_buf.append(wav)
        elif is_emo:
            emo_buf.append(wav)

        while neu_buf and emo_buf and yielded < max_pairs:
            yield neu_buf.pop(0), emo_buf.pop(0)
            yielded += 1


def compute_emotion_vector_streaming(
    pair_gen: Generator, model, target_layer_idx: int, emotion_name: str = "",
) -> torch.Tensor:
    """Compute emotion vector using streaming running means."""
    neu_rm, emo_rm = RunningMean(), RunningMean()

    for neu_wav, emo_wav in tqdm(pair_gen, desc=f"Streaming: {emotion_name}"):
        h_n = extract_hidden_states(neu_wav, model, target_layer_idx)
        h_e = extract_hidden_states(emo_wav, model, target_layer_idx)
        if h_n is not None and h_e is not None:
            neu_rm.update(h_n.cpu())
            emo_rm.update(h_e.cpu())
        del neu_wav, emo_wav
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if neu_rm.count == 0:
        raise ValueError(f"No states for '{emotion_name}'.")

    logger.info(f"Samples — neutral: {neu_rm.count}, emotional: {emo_rm.count}")

    v = emo_rm.get() - neu_rm.get()
    norm = v.norm()
    if norm < 1e-8:
        logger.warning(f"Near-zero norm ({norm:.2e}); activations may overlap.")
    v = v / norm

    logger.info(f"'{emotion_name}' ||v||={v.norm().item():.6f}, raw_mag={norm.item():.4f}")
    return v


def main():
    parser = argparse.ArgumentParser(description="Extract emotion vectors.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--esd_root", type=str)
    src.add_argument("--hf_dataset", type=str)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--output_dir", type=str, default="data/vectors")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--max_pairs", type=int, default=50)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    config = load_config(args.config)
    tgt_layer = config["steering"]["target_layer"]
    sr = config["audio"]["codec_sample_rate"]
    model, _, _ = load_parler_tts(config)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for emotion in EMOTIONS:
        logger.info(f"\n{'='*60}\nExtracting: {emotion}\n{'='*60}")
        try:
            if args.hf_dataset:
                gen = streaming_hf_generator(args.hf_dataset, emotion, args.max_pairs, sr)
            else:
                gen = local_pair_generator(Path(args.esd_root), emotion, args.max_pairs, sr)

            v = compute_emotion_vector_streaming(gen, model, tgt_layer, emotion)
            assert abs(v.norm().item() - 1.0) < 1e-5, f"||v||={v.norm().item()}"
            torch.save(v.cpu(), out / f"{emotion.lower()}.pt")
            logger.info(f"Saved: {out / f'{emotion.lower()}.pt'}")
        except Exception as e:
            logger.error(f"Failed {emotion}: {e}", exc_info=True)

    logger.info("\n✅ Extraction complete.")


if __name__ == "__main__":
    main()
