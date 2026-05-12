"""EmotionAl - Whisper Helper"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np

from src.core.model_loader import DEVICE

logger = logging.getLogger(__name__)


def transcribe_with_timestamps(
    audio_path: str,
    model=None,
    processor=None,
    language: str = "en",
) -> Dict:
    """Transcribe audio and return word-level timestamps."""
    import librosa

    if model is None or processor is None:
        from src.core.model_loader import load_whisper
        model, processor = load_whisper()

    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    logger.info(f"Audio loaded: {Path(audio_path).name}, duration={len(audio)/sr:.2f}s")

    input_features = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
    ).input_features.to(DEVICE)

    with torch.no_grad():
        predicted_ids = model.generate(
            input_features,
            language=language,
            return_timestamps=True,
            task="transcribe",
        )

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True,
        decode_with_timestamps=True,
    )[0]

    words = _parse_whisper_timestamps(transcription, processor, predicted_ids)

    # Clean text: strip ALL Whisper special tokens (<|0.00|>, <|notimestamps|>, etc.)
    clean_text = re.sub(r"<\|[^|]*\|>", "", transcription).strip()
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    result = {
        "text": clean_text,
        "words": words,
    }

    logger.info(f"Transcription: '{result['text']}'")
    logger.info(f"Word segments: {len(words)}")

    return result


def _parse_whisper_timestamps(
    raw_text: str,
    processor,
    predicted_ids: torch.Tensor,
) -> List[Dict]:
    """Parse word-level timestamps from Whisper output."""
    words = []
    timestamp_pattern = re.compile(r"<\|(\d+\.\d+)\|>")

    parts = timestamp_pattern.split(raw_text)

    current_time = 0.0
    for i, part in enumerate(parts):
        try:
            t = float(part)
            current_time = t
        except ValueError:
            text = part.strip()
            if text:
                next_time = current_time
                for j in range(i + 1, len(parts)):
                    try:
                        next_time = float(parts[j])
                        break
                    except ValueError:
                        continue

                if next_time <= current_time:
                    next_time = current_time + 0.5

                for word in text.split():
                    word = word.strip()
                    if word:
                        word_duration = (next_time - current_time) / max(
                            len(text.split()), 1
                        )
                        words.append({
                            "word": word,
                            "start": round(current_time, 3),
                            "end": round(current_time + word_duration, 3),
                        })
                        current_time += word_duration

    return words


def transcribe_simple(audio_path: str) -> str:
    """Simple transcription without timestamps."""
    result = transcribe_with_timestamps(audio_path)
    return result["text"]
