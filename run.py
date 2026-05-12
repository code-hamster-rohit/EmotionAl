"""EmotionAl -- One-Click Automation Script"""

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
VECTORS_DIR = PROJECT_ROOT / "data" / "vectors"
OUTPUT_DIR = PROJECT_ROOT / "output"
ENV_FILE = PROJECT_ROOT / ".env"

HF_DATASET = "emns/Emotional-Speech-Dataset-ESD"
MAX_PAIRS = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run")


def banner(text: str) -> None:
    width = 64
    print(f"\n{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}\n")


def run_cmd(cmd: list[str], check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    log.info(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, **kwargs)


def pip_install(*packages: str) -> None:
    run_cmd([sys.executable, "-m", "pip", "install", "--quiet", *packages])


def load_env_file() -> None:
    if ENV_FILE.exists():
        with open(ENV_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())
        log.info(f"Loaded environment from {ENV_FILE}")


def vectors_exist() -> bool:
    if not VECTORS_DIR.exists():
        return False
    pt_files = list(VECTORS_DIR.glob("*.pt"))
    return len(pt_files) >= 3


def prompt_for_input_audio() -> str:
    print("Enter the path to your input audio file (.wav):")
    while True:
        path = input("  Audio path: ").strip().strip('"').strip("'")
        if Path(path).is_file():
            return str(Path(path).resolve())
        print(f"  [X] File not found: {path}")


def prompt_for_api_key() -> None:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        return

    print("No LLM API key found in environment or .env file.")
    print("  1) Enter a Gemini API key")
    print("  2) Enter an OpenAI API key")
    print("  3) Skip\n")

    choice = input("  Choice [1/2/3]: ").strip()

    if choice == "1":
        key = input("  GEMINI_API_KEY: ").strip()
        os.environ["GEMINI_API_KEY"] = key
        with open(ENV_FILE, "a") as f:
            f.write(f"\nGEMINI_API_KEY={key}\n")
    elif choice == "2":
        key = input("  OPENAI_API_KEY: ").strip()
        os.environ["OPENAI_API_KEY"] = key
        with open(ENV_FILE, "a") as f:
            f.write(f"\nOPENAI_API_KEY={key}\n")


def phase_0_setup() -> None:
    banner("PHASE 0 -- Environment Setup")
    v = sys.version_info
    log.info(f"Python {v.major}.{v.minor}.{v.micro}")

    try:
        import torch
        if torch.cuda.is_available():
            log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            log.info("GPU: None (using CPU)")
    except ImportError:
        pass

    log.info("Installing dependencies...")
    req_file = PROJECT_ROOT / "requirements.txt"
    if req_file.exists():
        run_cmd([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(req_file)], check=False)

    load_env_file()


def phase_1_extract(force: bool = False) -> None:
    banner("PHASE 1 -- Emotion Vector Extraction (Streaming)")

    if vectors_exist() and not force:
        log.info("Vectors already exist. Skipping extraction.")
        return

    cmd = [
        sys.executable, "-m", "src.core.extractor",
        "--hf_dataset", HF_DATASET,
        "--streaming",
        "--output_dir", str(VECTORS_DIR),
        "--config", str(CONFIG_PATH),
        "--max_pairs", str(MAX_PAIRS),
    ]

    start = time.time()
    result = run_cmd(cmd, check=False)
    elapsed = time.time() - start

    if result.returncode != 0:
        log.error("Extraction failed")
        return

    log.info(f"\n[OK] Extraction complete in {elapsed:.0f}s")


def phase_2_steer(
    input_audio: str,
    output_path: str = None,
    description: str = "A female speaker with a clear, expressive voice in a quiet room.",
    schedule_path: str = None,
) -> str:
    banner("PHASE 2 -- Emotion Steering Pipeline")

    if not vectors_exist():
        log.error("No emotion vectors found.")
        sys.exit(1)

    if output_path is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(OUTPUT_DIR / f"{Path(input_audio).stem}_steered.wav")

    cmd = [
        sys.executable, "-m", "src.main",
        "--input", input_audio,
        "--output", output_path,
        "--config", str(CONFIG_PATH),
        "--description", description,
    ]

    if schedule_path:
        cmd.extend(["--schedule", schedule_path])
    else:
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
            log.error("No LLM API key found.")
            sys.exit(1)

    start = time.time()
    result = run_cmd(cmd, check=False)
    elapsed = time.time() - start

    if result.returncode != 0:
        log.error("Pipeline failed")
        return None

    log.info(f"\n[OK] Steered audio generated in {elapsed:.0f}s")
    return output_path


def phase_3_summary(output_path: str) -> None:
    banner("PHASE 3 -- Summary")
    if output_path is None:
        return

    output = Path(output_path)
    if output.exists():
        log.info(f"Output file: {output} ({output.stat().st_size / 1e6:.1f} MB)")

    schedule_json = output.parent / "emotion_schedule.json"
    if schedule_json.exists():
        with open(schedule_json) as f:
            schedule = json.load(f)
        log.info(f"\nEmotion Schedule ({len(schedule)} segments):")
        for seg in schedule:
            emotions_str = ", ".join(f"{e}: {w:.0%}" for e, w in seg.get("emotions", {}).items())
            log.info(f"  [{seg['start']:5.2f}s -> {seg['end']:5.2f}s]  {emotions_str}")

    print(f"\n{'=' * 64}\n  [OK] EmotionAl pipeline complete!\n  Output: {output_path}\n{'=' * 64}\n")


def main():
    global MAX_PAIRS
    import argparse

    parser = argparse.ArgumentParser(description="EmotionAl automation script")
    parser.add_argument("--input", "-i", type=str, default=None)
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--description", "-d", type=str, default="A female speaker with a clear, expressive voice in a quiet room.")
    parser.add_argument("--schedule", "-s", type=str, default=None)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()

    if args.max_pairs is not None:
        MAX_PAIRS = args.max_pairs

    print("\n  +----------------------------------------------+\n  |   EmotionAl - Latent Vector Steering v0.1   |\n  +----------------------------------------------+\n")

    phase_0_setup()

    if not args.skip_extract:
        phase_1_extract(force=args.force_extract)

    if args.extract_only:
        return

    input_audio = args.input
    if input_audio is None:
        prompt_for_api_key()
        input_audio = prompt_for_input_audio()
    else:
        input_audio = str(Path(input_audio).resolve())
        if not Path(input_audio).is_file():
            log.error(f"Input file not found: {input_audio}")
            sys.exit(1)
        if not args.schedule:
            prompt_for_api_key()

    output_path = phase_2_steer(input_audio, args.output, args.description, args.schedule)
    phase_3_summary(output_path)


if __name__ == "__main__":
    main()
