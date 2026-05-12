# EmotionAl - Latent Vector Steering for Prosody Manipulation
"""
EmotionAl: A research toolkit for Activation Steering on Parler-TTS.

This package implements Representation Engineering (RepE) techniques to inject
emotions into synthesized speech via latent vector arithmetic in the
transformer decoder's hidden state space.

Key Concepts:
    - Activation Steering: Modifying intermediate hidden states during inference
      to shift the output distribution toward a target emotion.
    - Multi-Emotion Blending: Linear combination of emotion direction vectors
      to create composite emotional expressions.
    - Temporal Steering: Applying different emotion vectors to different
      time segments of the generated speech, driven by an LLM-generated
      'Emotional Schedule'.

Reference:
    Zou et al., "Representation Engineering: A Top-Down Approach to AI Transparency"
    (2023). https://arxiv.org/abs/2310.01405
"""

__version__ = "0.1.0"
__author__ = "EmotionAl Research"
