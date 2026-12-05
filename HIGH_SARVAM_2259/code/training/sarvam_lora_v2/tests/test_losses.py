from dataclasses import dataclass

import pytest
import torch

from sarvam_lora_sft.losses import compute_training_loss


@dataclass
class SyntheticOutput:
    logits: torch.Tensor
    mask: torch.Tensor
    text_logits: torch.Tensor
    text_mask: torch.Tensor


def _output(batch=1, time=3, audio_vocab=5, text_vocab=8):
    audio = torch.zeros(batch, 16, time, audio_vocab, requires_grad=True)
    text = torch.zeros(batch, 1, time, text_vocab, requires_grad=True)
    audio_mask = torch.ones(batch, 16, time, dtype=torch.bool)
    text_mask = torch.ones(batch, 1, time, dtype=torch.bool)
    return SyntheticOutput(audio, audio_mask, text, text_mask)


def _targets(batch=1, time=3):
    # Include audio silence (ID 0), ordinary text, PAD (3), and end-PAD (0).
    values = torch.ones(batch, 33, time, dtype=torch.long)
    values[:, 0, :] = torch.tensor([1, 3, 0])[:time]
    values[:, 1:17, :] = 0
    # Conditioning-only Hindi channels must not affect the supervised loss.
    values[:, 17:33, :] = 10_000
    return values


def test_masked_nan_logits_are_excluded_before_cross_entropy():
    output = _output()
    targets = _targets()
    output.mask[:, :, 1] = False
    output.text_mask[:, :, 1] = False
    output.logits.data[:, :, 1, :] = float("nan")
    output.text_logits.data[:, :, 1, :] = float("nan")

    result = compute_training_loss(output, targets)

    assert torch.isfinite(result.total)
    assert result.text_count == 2
    assert result.codebook_counts == (2,) * 16
    result.total.backward()
    assert output.logits.grad is not None
    assert torch.isfinite(output.logits.grad[:, :, [0, 2], :]).all()


def test_audio_silence_pad_and_end_pad_are_valid_by_default():
    output = _output()
    result = compute_training_loss(output, _targets())

    assert result.text_count == 3
    assert result.codebook_counts == (3,) * 16
    assert result.text_loss.item() == pytest.approx(torch.log(torch.tensor(8.0)).item())
    assert result.audio_loss.item() == pytest.approx(torch.log(torch.tensor(5.0)).item())


def test_structural_padding_is_excluded_from_all_heads():
    output = _output()
    targets = _targets()
    structural = torch.tensor([[True, False, True]])

    result = compute_training_loss(output, targets, structural_mask=structural)

    assert result.text_count == 2
    assert result.codebook_counts == (2,) * 16


def test_codebook_weights_control_total_without_changing_component_metrics():
    output = _output()
    targets = _targets()
    weights = [0.0] * 16
    weights[4] = 2.0

    result = compute_training_loss(
        output, targets, text_weight=3.0, codebook_weights=weights
    )

    expected = 3 * result.text_loss + 2 * result.codebook_losses[4]
    torch.testing.assert_close(result.total, expected)
    assert len(result.codebook_losses) == 16
    assert len(result.codebook_counts) == 16


def test_audio_weight_scales_all_sixteen_codebook_losses():
    output = _output()
    targets = _targets()

    result = compute_training_loss(
        output,
        targets,
        text_weight=2.0,
        audio_weight=0.25,
    )

    torch.testing.assert_close(
        result.total,
        2.0 * result.text_loss + 0.25 * result.audio_loss,
    )


def test_text_padding_weight_is_optional_and_does_not_mask_pad_targets():
    output = _output()
    targets = _targets()
    targets[:, 0, 0] = 3

    default = compute_training_loss(output, targets)
    weighted = compute_training_loss(output, targets, text_padding_weight=0.0)

    assert default.text_count == weighted.text_count == 3
    assert default.text_loss.item() == pytest.approx(torch.log(torch.tensor(8.0)).item())
    assert weighted.text_loss.item() == pytest.approx(torch.log(torch.tensor(8.0)).item())


def test_active_out_of_range_target_fails_clearly():
    output = _output()
    targets = _targets()
    targets[:, 1, 0] = 5  # Audio vocabulary has IDs 0 through 4.

    with pytest.raises(ValueError, match="audio codebook 0.*outside valid range"):
        compute_training_loss(output, targets)


def test_all_empty_model_masks_raise_clear_error():
    output = _output()
    output.mask.zero_()
    output.text_mask.zero_()

    with pytest.raises(ValueError, match="text has no valid targets"):
        compute_training_loss(output, _targets())


def test_zero_token_and_external_length_mask_are_combined_with_model_mask():
    output = _output()
    targets = _targets()
    targets[:, 0, 0] = -1
    targets[:, 1:17, 0] = -1

    result = compute_training_loss(
        output,
        targets,
        length_mask=torch.tensor([[False, True, True]]),
    )

    assert result.text_count == 2
    assert result.codebook_counts == (2,) * 16
