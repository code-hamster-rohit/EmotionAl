"""EmotionAl - Main Execution Pipeline"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import soundfile as sf

from src.core.model_loader import DEVICE, load_config, load_parler_tts, get_decoder_layer
from src.core.analyzer import VectorManager
from src.core.steerer import SteeringHook, build_schedule_from_segments
from src.utils.audio_processing import (
    map_emotion_schedule_to_tokens,
    estimate_total_tokens,
    compute_token_rate,
)
from src.utils.whisper_helper import transcribe_with_timestamps
from src.utils.visualizer import plot_steering_schedule

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


EMOTION_SCHEDULE_PROMPT = """You are an expert in speech prosody and emotional analysis.

Analyze the following transcription and generate an "Emotional Schedule" — a
JSON array that maps time segments to emotions with intensity weights.

Transcription: "{text}"
Word timestamps: {words}
Total duration: {duration:.2f} seconds

Rules:
1. Each segment must have "start" (seconds), "end" (seconds), and "emotions" (dict).
2. Emotion weights in each segment must sum to 1.0.
3. Available emotions: neutral, happy, sad, angry, surprise.
4. Consider the semantic content, punctuation, and natural speech patterns.
5. Create smooth, natural emotional transitions.

Output ONLY the JSON array, no other text. Example:
[
  {{"start": 0.0, "end": 2.5, "emotions": {{"neutral": 1.0}}}},
  {{"start": 2.5, "end": 5.0, "emotions": {{"angry": 0.8, "surprise": 0.2}}}}
]"""


def generate_emotion_schedule_gemini(
    text: str, words: List[Dict], duration: float, config: dict,
) -> List[Dict]:
    """Generate an emotion schedule using Google Gemini."""
    client = genai.Client()

    prompt = EMOTION_SCHEDULE_PROMPT.format(
        text=text,
        words=json.dumps(words, indent=2),
        duration=duration,
    )

    response = client.models.generate_content(
        model=config["llm"]["model"],
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=config["llm"]["temperature"],
            response_mime_type="application/json",
        ),
    )

    schedule = json.loads(response.text)
    logger.info(f"LLM generated {len(schedule)} emotion segments.")
    return schedule


def generate_emotion_schedule_openai(
    text: str, words: List[Dict], duration: float, config: dict,
) -> List[Dict]:
    """Generate an emotion schedule using OpenAI."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai required. pip install openai")

    client = OpenAI()

    prompt = EMOTION_SCHEDULE_PROMPT.format(
        text=text,
        words=json.dumps(words, indent=2),
        duration=duration,
    )

    response = client.chat.completions.create(
        model=config["llm"]["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=config["llm"]["temperature"],
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)
    if isinstance(result, dict):
        for key in ["schedule", "emotions", "segments"]:
            if key in result:
                result = result[key]
                break

    logger.info(f"LLM generated {len(result)} emotion segments.")
    return result


def generate_emotion_schedule(
    text: str, words: List[Dict], duration: float, config: dict,
) -> List[Dict]:
    """Route to the configured LLM provider."""
    provider = config["llm"]["provider"].lower()
    if provider == "gemini":
        return generate_emotion_schedule_gemini(text, words, duration, config)
    elif provider == "openai":
        return generate_emotion_schedule_openai(text, words, duration, config)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def generate_steered_speech(
    text: str,
    model,
    tokenizer,
    desc_tokenizer,
    hook: SteeringHook,
    description: str = "A female speaker with a clear voice in a quiet room.",
    max_new_tokens: int = 2048,
) -> torch.Tensor:
    """Run Parler-TTS inference with the steering hook active."""
    desc_inputs = desc_tokenizer(
        description, return_tensors="pt", padding=True
    ).to(DEVICE)

    text_inputs = tokenizer(
        text, return_tensors="pt", padding=True
    ).to(DEVICE)

    logger.info(f"Generating speech: '{text[:80]}...'")
    logger.info(f"Description: '{description}'")

    with torch.no_grad():
        generation = model.generate(
            input_ids=desc_inputs.input_ids,
            attention_mask=desc_inputs.attention_mask,
            prompt_input_ids=text_inputs.input_ids,
            prompt_attention_mask=text_inputs.attention_mask,
            max_new_tokens=1000,
            do_sample=True,
        )

    audio = generation.cpu().squeeze()
    logger.info(f"Generated audio: {audio.shape}, dtype={audio.dtype}")

    return audio


def run_pipeline(
    input_audio: str,
    output_path: str = "output/steered_output.wav",
    config_path: str = "config.yaml",
    description: str = "A female speaker with a clear voice in a quiet room.",
    visualize: bool = True,
    schedule_override: Optional[List[Dict]] = None,
) -> str:
    """Execute the full EmotionAl pipeline."""
    config = load_config(config_path)

    logger.info("=" * 60)
    logger.info("STEP 1: Transcribing input audio with Whisper")
    logger.info("=" * 60)

    transcription = transcribe_with_timestamps(input_audio)
    text = transcription["text"]
    words = transcription["words"]

    if not words:
        raise ValueError("Whisper returned no word segments.")

    duration = words[-1]["end"] if words else 0.0
    logger.info(f"Transcription: '{text}'")
    logger.info(f"Duration: {duration:.2f}s, Words: {len(words)}")

    logger.info("=" * 60)
    logger.info("STEP 2: Generating Emotional Schedule via LLM")
    logger.info("=" * 60)

    if schedule_override:
        emotion_schedule = schedule_override
        logger.info("Using provided schedule override.")
    else:
        emotion_schedule = generate_emotion_schedule(
            text, words, duration, config
        )

    logger.info(f"Schedule: {json.dumps(emotion_schedule, indent=2)}")

    if visualize:
        viz_path = str(Path(output_path).parent / "schedule_plot.png")
        plot_steering_schedule(
            emotion_schedule,
            total_duration=duration,
            save_path=viz_path,
            show=False,
        )

    logger.info("=" * 60)
    logger.info("STEP 3: Mapping timestamps to token indices")
    logger.info("=" * 60)

    codec_sr = config["audio"]["codec_sample_rate"]
    hop_length = config["audio"]["hop_length"]

    token_schedule = map_emotion_schedule_to_tokens(
        emotion_schedule, codec_sr, hop_length
    )
    token_rate = compute_token_rate(codec_sr, hop_length)
    total_tokens = estimate_total_tokens(duration, codec_sr, hop_length)
    logger.info(f"Token rate: {token_rate:.2f} tok/s, Total: ~{total_tokens}")

    logger.info("=" * 60)
    logger.info("STEP 4: Loading model, vectors, and building schedule")
    logger.info("=" * 60)

    model, tokenizer, desc_tokenizer = load_parler_tts(config)

    vec_manager = VectorManager(config["vectors"]["directory"])
    emotion_vectors = vec_manager.load_all()

    if not emotion_vectors:
        raise FileNotFoundError(
            "No emotion vectors found. Run the extractor first: "
            "python -m src.core.extractor --esd_root data/esd"
        )

    target_layer_idx = config["steering"]["target_layer"]
    default_alpha = config["steering"]["default_alpha"]

    steering_schedule = build_schedule_from_segments(
        segment_defs=token_schedule,
        emotion_vectors=emotion_vectors,
        global_alpha=default_alpha,
    )

    target_layer = get_decoder_layer(model, target_layer_idx)

    logger.info("=" * 60)
    logger.info("STEP 5: Generating steered speech")
    logger.info("=" * 60)

    with SteeringHook(
        target_layer=target_layer,
        schedule=steering_schedule,
        log_shapes=config["logging"]["log_tensor_shapes"],
    ) as hook:
        audio = generate_steered_speech(
            text=text,
            model=model,
            tokenizer=tokenizer,
            desc_tokenizer=desc_tokenizer,
            hook=hook,
            description=description,
        )

    logger.info("=" * 60)
    logger.info("STEP 6: Saving output")
    logger.info("=" * 60)

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    output_sr = config["audio"]["codec_sample_rate"]
    sf.write(output_path, audio.numpy(), output_sr)
    logger.info(f"Steered audio saved: {output_path}")

    schedule_path = output_dir / "emotion_schedule.json"
    with open(schedule_path, "w") as f:
        json.dump(emotion_schedule, f, indent=2)
    logger.info(f"Schedule saved: {schedule_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="EmotionAl - Latent Vector Steering for Prosody Manipulation"
    )
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--output", "-o", type=str, default="output/steered_output.wav")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--description", type=str,
                        default="A female speaker with a clear voice in a quiet room.")
    parser.add_argument("--schedule", type=str, default=None)
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    schedule_override = None
    if args.schedule:
        with open(args.schedule, "r") as f:
            schedule_override = json.load(f)

    output = run_pipeline(
        input_audio=args.input,
        output_path=args.output,
        config_path=args.config,
        description=args.description,
        visualize=not args.no_viz,
        schedule_override=schedule_override,
    )

    print(f"\n[OK] Done! Steered audio saved to: {output}")


if __name__ == "__main__":
    main()
