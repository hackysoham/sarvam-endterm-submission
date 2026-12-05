"""Training Pair Construction - v2 Augmentation & Silence."""

from .augment import (
    DEFAULT_AUGMENT_CONFIG,
    DynamicAugmenter,
    augmentation_rng,
    augment_config_sha256,
    AudioTransforms,
)

from .silence_v9 import (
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
    SILENCE_POLICY_V9,
    SILENCE_POLICY_NAME,
)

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
    "SILENCE_POLICY_V9",
    "SILENCE_POLICY_NAME",
]