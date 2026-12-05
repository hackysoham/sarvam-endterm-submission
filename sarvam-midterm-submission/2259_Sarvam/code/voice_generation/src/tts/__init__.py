"""Text-to-Speech synthesis interfaces and model implementations."""
from .base import Synthesizer
from .omnivoice import OmniVoiceSynthesizer

__all__ = ["Synthesizer", "OmniVoiceSynthesizer"]
