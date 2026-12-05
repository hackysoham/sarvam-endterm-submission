"""Text generation and input sources."""
from .base import Sentence, TextSource
from .file import FileTextSource

__all__ = ["Sentence", "TextSource", "FileTextSource"]
