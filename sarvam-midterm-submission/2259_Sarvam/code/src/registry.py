from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Type

from src.aligner.base import AlignerModel
from src.aligner.vakyansh import VakyanshAligner
from src.asr.base import ASRModel
from src.asr.indic_transcribe import IndicTranscribeASR
from src.punctuation.base import PunctuationModel
from src.punctuation.cadence import CadencePunctuation

if TYPE_CHECKING:
    from src.t2t.base import T2TModel

_ASR_REGISTRY: dict[str, Type[ASRModel]] = {
    "indic_transcribe": IndicTranscribeASR,
}

_ALIGNER_REGISTRY: dict[str, Type[AlignerModel]] = {
    "vakyansh": VakyanshAligner,
}

_PUNCTUATION_REGISTRY: dict[str, Callable[..., PunctuationModel]] = {
    "cadence": CadencePunctuation,
    "cadence_fast": lambda **kw: CadencePunctuation(model="Cadence-Fast", **kw),
}


def get_asr(name: str, **kwargs: object) -> ASRModel:
    cls = _ASR_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown ASR model: {name!r}. Available: {list(_ASR_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]


def get_aligner(name: str, **kwargs: object) -> AlignerModel:
    cls = _ALIGNER_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown aligner: {name!r}. Available: {list(_ALIGNER_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]


def get_punctuation(name: str = "cadence", **kwargs: object) -> PunctuationModel:
    cls = _PUNCTUATION_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown punctuation model: {name!r}. Available: {list(_PUNCTUATION_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]


def get_t2t(name: str = "default", **kwargs: object) -> T2TModel:
    from src.t2t.base import T2TModel
    from src.t2t.pipeline import IndicTransOnlyT2T, T2TPipeline

    registry: dict[str, Type[T2TModel]] = {
        "indictrans_llm": T2TPipeline,
        "default": T2TPipeline,
        "indictrans2": IndicTransOnlyT2T,
        "nmt_only": IndicTransOnlyT2T,
    }
    cls = registry.get(name)
    if cls is None:
        raise KeyError(f"Unknown T2T model: {name!r}. Available: {list(registry)}")
    return cls(**kwargs)  # type: ignore[arg-type]
