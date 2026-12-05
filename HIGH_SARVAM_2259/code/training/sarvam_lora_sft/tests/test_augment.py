import numpy as np
import pytest

from sarvam_lora_sft.augment import (
    DEFAULT_AUGMENT_CONFIG,
    AudioTransforms,
    DynamicAugmenter,
    augment_config_sha256,
    augmentation_rng,
)


def tone(seconds=2.0, sr=24_000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.mark.parametrize("noise_type", DEFAULT_AUGMENT_CONFIG["params"]["noise"]["types"])
def test_every_noise_type_generates_finite_unit_noise(noise_type):
    # brown_drone used to raise UnboundLocalError.
    noise = AudioTransforms.generate_noise(noise_type, 24_000, 24_000, np.random.default_rng(0))
    assert noise.shape == (24_000,)
    assert np.isfinite(noise).all()
    assert np.std(noise) == pytest.approx(1.0, rel=1e-3)


def test_default_augmenter_is_24k_and_never_changes_length():
    augmenter = DynamicAugmenter()
    assert augmenter.sr == 24_000
    wav = tone()
    for variant in range(60):
        out, _, applied = augmenter(wav, augmentation_rng(7, "pair", variant))
        assert out.shape == wav.shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all() and np.abs(out).max() <= 1.0
        assert not set(applied) & {"time_stretch", "time_shift"}


def test_same_seed_pair_variant_is_bit_identical_and_variants_differ():
    augmenter = DynamicAugmenter()
    wav = tone()
    outputs = {}
    for variant in range(1, 8):
        first = augmenter(wav, augmentation_rng(3, "rec-1", variant))
        second = augmenter(wav, augmentation_rng(3, "rec-1", variant))
        assert first[2] == second[2]
        np.testing.assert_array_equal(first[0], second[0])
        outputs[variant] = first[0]
    assert any(not np.array_equal(outputs[1], other) for other in outputs.values())


def test_timing_augmentations_are_refused_unless_explicitly_allowed():
    import copy

    config = copy.deepcopy(DEFAULT_AUGMENT_CONFIG)
    config["individual_weights"]["time_stretch"] = 0.1
    with pytest.raises(ValueError, match="Timing augmentations"):
        DynamicAugmenter(config)
    DynamicAugmenter(config, allow_timing_changes=True)


def test_rng_is_required():
    with pytest.raises(TypeError):
        DynamicAugmenter()(tone(), rng=None)


def test_config_digest_is_stable_and_sensitive():
    import copy

    config = copy.deepcopy(DEFAULT_AUGMENT_CONFIG)
    assert augment_config_sha256(config) == augment_config_sha256(DEFAULT_AUGMENT_CONFIG)
    config["params"]["gain"]["max_db"] = 3.0
    assert augment_config_sha256(config) != augment_config_sha256(DEFAULT_AUGMENT_CONFIG)
