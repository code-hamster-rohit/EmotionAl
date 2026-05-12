"""EmotionAl - Vector Manager (Analyzer)"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch

from src.core.model_loader import DEVICE

logger = logging.getLogger(__name__)


class VectorManager:
    """Manages emotion direction vectors for activation steering."""

    SUPPORTED_EMOTIONS = ["neutral", "happy", "sad", "angry", "surprise"]

    def __init__(self, vector_dir: str = "data/vectors"):
        self.vector_dir = Path(vector_dir)
        self.vectors: Dict[str, torch.Tensor] = {}

        if not self.vector_dir.exists():
            logger.warning(f"Vector directory not found: {self.vector_dir}")

    def load_all(self) -> Dict[str, torch.Tensor]:
        """Load all available emotion vectors from the vector directory."""
        if not self.vector_dir.exists():
            raise FileNotFoundError(f"Vector directory missing: {self.vector_dir}")

        for pt_file in self.vector_dir.glob("*.pt"):
            emotion_name = pt_file.stem.lower()
            try:
                vec = torch.load(pt_file, map_location=DEVICE, weights_only=True)
                if vec.dim() != 1:
                    logger.warning(f"Skipping {emotion_name}: expected 1-D, got {vec.dim()}-D")
                    continue
                self.vectors[emotion_name] = vec.to(DEVICE)
                logger.info(f"Loaded '{emotion_name}' vector: norm={vec.norm().item():.4f}")
            except Exception as e:
                logger.error(f"Failed to load {pt_file}: {e}")

        logger.info(f"Loaded {len(self.vectors)} emotion vectors.")
        return self.vectors

    def load_single(self, emotion: str) -> torch.Tensor:
        """Load a single emotion vector by name."""
        if emotion in self.vectors:
            return self.vectors[emotion]

        pt_path = self.vector_dir / f"{emotion}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Vector file not found: {pt_path}")

        vec = torch.load(pt_path, map_location=DEVICE, weights_only=True)
        self.vectors[emotion] = vec.to(DEVICE)
        return vec

    def get_blended_vector(self, weights: Dict[str, float]) -> torch.Tensor:
        """Compute a blended emotion vector from weighted components."""
        if not weights:
            raise ValueError("Weights dict is empty.")

        blended = None
        for emotion, weight in weights.items():
            if emotion not in self.vectors:
                try:
                    self.load_single(emotion)
                except FileNotFoundError:
                    logger.error(f"Cannot find vector for '{emotion}'. Skipping.")
                    continue

            vec = self.vectors[emotion]
            if blended is None:
                blended = torch.zeros_like(vec)
            blended += weight * vec

        if blended is None:
            raise ValueError("No valid emotion vectors found for blending.")

        logger.info(f"Blended vector: {weights} -> norm={blended.norm().item():.4f}")
        return blended

    def list_available(self) -> List[str]:
        return list(self.vectors.keys())

    def save_vector(self, emotion: str, vector: torch.Tensor) -> Path:
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        save_path = self.vector_dir / f"{emotion}.pt"
        torch.save(vector.cpu(), save_path)
        self.vectors[emotion] = vector.to(DEVICE)
        logger.info(f"Saved '{emotion}' vector to {save_path}")
        return save_path
