"""Training Pair Construction - v2 Augmentation, Silence & English Audio Generation."""

from .augment import (
    DEFAULT_AUGMENT_CONFIG,
    DynamicAugmenter,
    augmentation_rng,
    augment_config_sha256,
    AudioTransforms,
)

from .silence_v2 import (
    POLICIES as SILENCE_POLICIES,
    Policy as SilencePolicy,
    build_plan,
    merge_punct_tokens,
    deadlines,
    unshift_tokens,
)

from .causal_offset import (
    FRAME_S,
    token_spans,
    clip_offset,
    splice_plan,
    apply_plan,
    shift_words,
    deadlines as causal_deadlines,
)

from .causal_pairs import (
    build_pair_manifest,
    token_timings,
    BULBUL_SETTINGS,
    PLAN_POLICY,
    AUGMENT_CONFIG,
    AUGMENT_CONFIG_SHA256,
    SILENCE_POLICY_V2,
    SILENCE_POLICY_NAME,
)

try:  # optional: TTS generation needs the `sarvamai` client package
    from .english_audio_generation import (
        TTSResult,
        SarvamTTSClient,
        generate_audio_batch,
        upload_to_huggingface,
        load_manifest,
        chunk_dataset,
        fetch_processed_ids,
        process_record,
        TTS_MODEL,
        TTS_SPEAKER,
        TTS_LANGUAGE,
        TTS_SAMPLE_RATE,
        TTS_PACE,
        TTS_TEMPERATURE,
        HF_REPO_ID,
        REMOTE_META_PATH,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_MAX_WORKERS,
        DEFAULT_CHUNK_PARTS,
    )
except ImportError:  # core pair construction must stay importable without it
    pass

__all__ = [
    # Augmentation
    "DEFAULT_AUGMENT_CONFIG",
    "DynamicAugmenter",
    "augmentation_rng",
    "augment_config_sha256",
    "AudioTransforms",
    # Silence v9
    "SILENCE_POLICIES",
    "SilencePolicy",
    "build_plan",
    "merge_punct_tokens",
    "deadlines",
    "unshift_tokens",
    # Causal offset
    "FRAME_S",
    "token_spans",
    "clip_offset",
    "splice_plan",
    "apply_plan",
    "shift_words",
    "causal_deadlines",
    # Pair construction
    "build_pair_manifest",
    "token_timings",
    "BULBUL_SETTINGS",
    "PLAN_POLICY",
    "AUGMENT_CONFIG",
    "AUGMENT_CONFIG_SHA256",
    "SILENCE_POLICY_V2",
    "SILENCE_POLICY_NAME",
]

if "TTSResult" in globals():
    __all__ += [
        # English Audio Generation (optional sarvamai dependency)
        "TTSResult",
        "SarvamTTSClient",
        "generate_audio_batch",
        "upload_to_huggingface",
        "load_manifest",
        "chunk_dataset",
        "fetch_processed_ids",
        "process_record",
        "TTS_MODEL",
        "TTS_SPEAKER",
        "TTS_LANGUAGE",
        "TTS_SAMPLE_RATE",
        "TTS_PACE",
        "TTS_TEMPERATURE",
        "HF_REPO_ID",
        "REMOTE_META_PATH",
        "DEFAULT_OUTPUT_DIR",
        "DEFAULT_MAX_WORKERS",
        "DEFAULT_CHUNK_PARTS",
    ]