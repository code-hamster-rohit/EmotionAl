# EmotionAl 🎭

**Latent Vector Steering for Prosody Manipulation via Representation Engineering (RepE)**

EmotionAl is a research-focused toolkit designed to manipulate the prosody and emotional expression of synthesized speech using **Activation Steering**. By intercepting and modifying the hidden states of the [Parler-TTS](https://github.com/huggingface/parler-tts) decoder during inference, we can shift the "personality" and "emotion" of the voice in real-time without retraining the model.

## 🚀 Overview

Traditional TTS models rely on static descriptions for voice control. EmotionAl takes this further by treating emotions as linear directions in the model's latent space. By applying "steering vectors" at specific decoder layers, we can:
- **Inject fine-grained emotions** (Happy, Sad, Angry, Surprise, etc.)
- **Blend multiple emotions** dynamically (e.g., 70% Angry + 30% Sad).
- **Control prosody temporally** using an LLM-generated schedule that maps emotional shifts to specific words and timestamps.

## 🛠️ Technology Stack

- **TTS Engine**: [Parler-TTS-mini-v1](https://huggingface.co/parler-tts/parler-tts-mini-v1) (Decoder-only architecture).
- **Transcription**: [Whisper-v3-Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) for word-level temporal alignment.
- **Orchestration**: LLM-based schedule generation (Gemini 1.5 Pro or GPT-4o).
- **Methodology**: Representation Engineering (RepE) via activation addition and L2-norm bounding.

## 📦 Installation

1. **Clone and Setup Environment**:
   ```bash
   git clone <repository-url>
   cd emotionAl
   python -m venv venv
   source venv/bin/activate  # Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure API Keys**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_key_here
   # OR
   OPENAI_API_KEY=your_openai_key_here
   ```

## 🎮 Usage

### 1. The One-Click Pipeline (Recommended)
Use the automation script `run.py` to handle everything from environment checks to final audio generation.

```bash
# Interactive mode (prompts for input)
python run.py

# Direct mode
python run.py --input test_audio.wav --description "A clear female voice in a quiet room."
```

### 2. Manual Extraction
If you have the [ESD (Emotional Speech Database)](https://github.com/HLT-nus/ESD) locally, you can extract your own vectors:
```bash
python -m src.core.extractor --esd_root data/esd --output_dir data/vectors
```
*Note: The `run.py` script can also stream these from HuggingFace without a full dataset download.*

### 3. Running the Pipeline Manually
```bash
python -m src.main --input speech.wav --output steered.wav --config config.yaml
```

## 🧠 How It Works

### 1. Vector Extraction
We compute the mean difference between "Neutral" and "Emotional" hidden states at a target layer (Layer 12).
`v_emotion = normalize(mean(h_emotional) - mean(h_neutral))`

### 2. Temporal Alignment
Whisper transcribes the input audio to get precise word timestamps. These are converted to Parler-TTS codec frames (86.13 Hz).

### 3. LLM Scheduling
An LLM analyzes the transcript and generates a JSON schedule:
```json
[
  {"start": 0.0, "end": 2.5, "emotions": {"happy": 0.8, "surprise": 0.2}},
  {"start": 2.5, "end": 5.0, "emotions": {"neutral": 1.0}}
]
```

### 4. Activation Steering
A `SteeringHook` is attached to the target decoder layer. During the autoregressive generation of audio tokens, the hook injects the weighted steering vector:
`h_steered = h_original + α · v_blended`

We apply **Dynamic L2-norm Bounding** (clamped at 1.15x original norm) to prevent the steering from destroying the semantic content of the speech, ensuring the voice stays clear while expressing the target emotion.

## 📊 Visualizations
The pipeline generates a `schedule_plot.png` for every run, allowing you to visualize the emotional transitions and steering intensity over time.

## ⚙️ Configuration (`config.yaml`)
- `steering.target_layer`: The layer to intercept (Layer 12 is optimal for mini-v1).
- `steering.default_alpha`: Steering strength (0.3 - 0.8 recommended).
- `audio.codec_sample_rate`: Set to 44100 for Parler-TTS.

## 📜 References
- Zou et al., *"Representation Engineering: A Top-Down Approach to AI Transparency"* (2023). [arXiv:2310.01405](https://arxiv.org/abs/2310.01405)
- [Parler-TTS Project](https://github.com/huggingface/parler-tts)
