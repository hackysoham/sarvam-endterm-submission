"""Audio conversion, verification checks, and multi-sentence composition."""
from .convert import prepare_wav, read_audio, write_wav16, resample, get_duration
from .checks import trim_silence_and_tails, check_speaking_rate, is_silent_or_invalid_len
from .compose import compose_sessions

__all__ = [
    "prepare_wav",
    "read_audio",
    "write_wav16",
    "resample",
    "get_duration",
    "trim_silence_and_tails",
    "check_speaking_rate",
    "is_silent_or_invalid_len",
    "compose_sessions",
]
