"""EmotionAl - Model Loader (lazy-loaded singletons for Parler-TTS and Whisper)"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
import yaml

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"EmotionAl device: {DEVICE}")

_CONFIG_CACHE: Optional[dict] = None


def load_config(config_path: str = "config.yaml") -> dict:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path.absolute()}")
        with open(path, "r", encoding="utf-8") as f:
            _CONFIG_CACHE = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {path.absolute()}")
    return _CONFIG_CACHE


_PARLER_MODEL = None
_PARLER_TOKENIZER = None
_PARLER_DESCRIPTION_TOKENIZER = None


def load_parler_tts(config: Optional[dict] = None) -> Tuple:
    """Load the Parler-TTS model and both tokenizers (text + description)."""
    global _PARLER_MODEL, _PARLER_TOKENIZER, _PARLER_DESCRIPTION_TOKENIZER

    if _PARLER_MODEL is not None:
        return _PARLER_MODEL, _PARLER_TOKENIZER, _PARLER_DESCRIPTION_TOKENIZER

    if config is None:
        config = load_config()

    model_id = config["model"]["parler_tts"]
    logger.info(f"Loading Parler-TTS model: {model_id}")

    try:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "parler-tts and transformers are required. "
            "Install with: pip install parler-tts transformers"
        ) from e

    _PARLER_MODEL = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(DEVICE)
    _PARLER_MODEL.eval()

    _PARLER_TOKENIZER = AutoTokenizer.from_pretrained(model_id)
    _PARLER_DESCRIPTION_TOKENIZER = AutoTokenizer.from_pretrained(model_id, padding_side="left")

    num_decoder_layers = _PARLER_MODEL.config.decoder.num_hidden_layers
    hidden_size = _PARLER_MODEL.config.decoder.hidden_size
    logger.info(
        f"Parler-TTS loaded | Decoder layers: {num_decoder_layers} | "
        f"Hidden size: {hidden_size} | Device: {DEVICE}"
    )

    return _PARLER_MODEL, _PARLER_TOKENIZER, _PARLER_DESCRIPTION_TOKENIZER


_WHISPER_MODEL = None
_WHISPER_PROCESSOR = None


def load_whisper(config: Optional[dict] = None) -> Tuple:
    """Load the Whisper model and processor."""
    global _WHISPER_MODEL, _WHISPER_PROCESSOR

    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL, _WHISPER_PROCESSOR

    if config is None:
        config = load_config()

    model_id = config["model"]["whisper"]
    logger.info(f"Loading Whisper model: {model_id}")

    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as e:
        raise ImportError("transformers is required. Install with: pip install transformers") from e

    _WHISPER_PROCESSOR = AutoProcessor.from_pretrained(model_id)
    _WHISPER_MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    _WHISPER_MODEL.eval()

    logger.info(f"Whisper loaded | Device: {DEVICE}")

    return _WHISPER_MODEL, _WHISPER_PROCESSOR


def get_decoder_layer(model, layer_idx: int):
    """Retrieve a specific decoder layer module from Parler-TTS."""
    try:
        decoder_layers = model.decoder.model.decoder.layers
        if layer_idx < 0 or layer_idx >= len(decoder_layers):
            raise IndexError(
                f"Layer {layer_idx} out of range. "
                f"Model has {len(decoder_layers)} decoder layers."
            )
        target = decoder_layers[layer_idx]
        logger.info(f"Target decoder layer {layer_idx}/{len(decoder_layers) - 1} acquired.")
        return target
    except AttributeError:
        logger.warning("Primary decoder layer path failed. Attempting alternative access...")
        try:
            decoder_layers = model.decoder.layers
            return decoder_layers[layer_idx]
        except AttributeError:
            raise AttributeError(
                "Could not locate decoder layers in the model architecture. "
                "Inspect model structure with `print(model)` and update "
                "`get_decoder_layer()` accordingly."
            )


def layer_sensitivity_search(
    model,
    steering_vector: "torch.Tensor",
    text: str = "Hello, how are you today?",
    description: str = "A female speaker with a clear voice.",
    alpha: float = 1.5,
) -> list:
    """Sweep all decoder layers and rank by steering responsiveness."""
    from transformers import AutoTokenizer

    try:
        num_layers = model.config.decoder.num_hidden_layers
    except AttributeError:
        logger.error("Cannot determine number of decoder layers.")
        return []

    logger.info(f"Layer sensitivity search across {num_layers} layers (α={alpha})")

    tokenizer = AutoTokenizer.from_pretrained(
        model.config.name_or_path if hasattr(model.config, "name_or_path")
        else "parler-tts/parler-tts-mini-v1"
    )
    desc_inputs = tokenizer(description, return_tensors="pt", padding=True).to(DEVICE)
    text_inputs = tokenizer(text, return_tensors="pt", padding=True).to(DEVICE)

    baseline_states = {}

    def capture_hook(layer_idx):
        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            baseline_states[layer_idx] = h.detach().clone()
        return fn

    handles = []
    for i in range(num_layers):
        layer = get_decoder_layer(model, i)
        handles.append(layer.register_forward_hook(capture_hook(i)))

    with torch.no_grad():
        model.generate(
            input_ids=desc_inputs.input_ids,
            attention_mask=desc_inputs.attention_mask,
            prompt_input_ids=text_inputs.input_ids,
            prompt_attention_mask=text_inputs.attention_mask,
            max_new_tokens=50,
        )

    for h in handles:
        h.remove()

    results = []
    vec = steering_vector.to(DEVICE)

    for layer_idx in range(num_layers):
        if layer_idx not in baseline_states:
            continue

        steered_states = {}

        def steer_hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            steered = h + alpha * vec.unsqueeze(0).unsqueeze(0)
            steered_states["h"] = steered.detach().clone()
            if isinstance(out, tuple):
                return (steered,) + out[1:]
            return steered

        layer = get_decoder_layer(model, layer_idx)
        handle = layer.register_forward_hook(steer_hook)

        try:
            with torch.no_grad():
                model.generate(
                    input_ids=desc_inputs.input_ids,
                    attention_mask=desc_inputs.attention_mask,
                    prompt_input_ids=text_inputs.input_ids,
                    prompt_attention_mask=text_inputs.attention_mask,
                    max_new_tokens=50,
                )
        finally:
            handle.remove()

        if "h" in steered_states:
            base = baseline_states[layer_idx].flatten().float()
            strd = steered_states["h"].flatten().float()
            min_len = min(base.shape[0], strd.shape[0])
            cos_sim = torch.nn.functional.cosine_similarity(
                base[:min_len].unsqueeze(0),
                strd[:min_len].unsqueeze(0),
            ).item()
            delta_norm = (strd[:min_len] - base[:min_len]).norm().item()

            results.append({
                "layer": layer_idx,
                "cosine_sim": round(cos_sim, 6),
                "delta_norm": round(delta_norm, 4),
            })

    results.sort(key=lambda r: r["cosine_sim"])

    logger.info("Layer Sensitivity Results (most responsive first):")
    for r in results[:5]:
        logger.info(
            f"  Layer {r['layer']:2d}: cos_sim={r['cosine_sim']:.6f}, "
            f"Δnorm={r['delta_norm']:.4f}"
        )

    return results
