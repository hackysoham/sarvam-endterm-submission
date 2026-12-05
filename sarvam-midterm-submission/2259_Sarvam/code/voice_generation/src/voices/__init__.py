"""Voice reference management, preparation, bank building, and assignment."""
from .bank import Reference, load_bank, save_bank, append_to_bank
from .assign import assign_voices

__all__ = ["Reference", "load_bank", "save_bank", "append_to_bank", "assign_voices"]
