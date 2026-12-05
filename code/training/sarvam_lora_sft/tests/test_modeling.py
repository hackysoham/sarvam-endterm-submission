from __future__ import annotations

import importlib.metadata
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sarvam_lora_sft import modeling


class FakeLoRALinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.base_layer = linear
        self.lora_A = nn.Linear(linear.in_features, rank, bias=False).to(
            device=device, dtype=dtype
        )
        self.lora_B = nn.Linear(rank, linear.out_features, bias=False).to(
            device=device, dtype=dtype
        )
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B(self.lora_A(x)) * self.scaling


class FakeFrozenWeightLoRALinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.frozen_W = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        self.frozen_b = (
            nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
            if linear.bias is not None
            else None
        )
        self.lora_A = nn.Linear(linear.in_features, rank, bias=False).to(
            device=device, dtype=dtype
        )
        self.lora_B = nn.Linear(rank, linear.out_features, bias=False).to(
            device=device, dtype=dtype
        )
        self.scaling = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.frozen_W, self.frozen_b) + (
            self.lora_B(self.lora_A(x)) * self.scaling
        )


def _replace_linears(
    module: nn.Module,
    rank: int,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, FakeLoRALinear(child, rank, alpha, device, dtype))
        else:
            _replace_linears(child, rank, alpha, device, dtype)
    return module


def _fake_lora_api() -> SimpleNamespace:
    def get_lora_moshi(
        lm: nn.Module,
        *,
        lora_weights: str | None,
        lora_rank: int,
        lora_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
        fuse_lora: bool,
    ) -> nn.Module:
        assert lora_weights is None
        assert device == torch.device("cpu")
        assert dtype == torch.float32
        assert fuse_lora is False
        return _replace_linears(
            lm, lora_rank, lora_alpha, device=device, dtype=dtype
        )

    return SimpleNamespace(get_lora_moshi=get_lora_moshi)


def _fake_ignoring_dtype_lora_api() -> SimpleNamespace:
    """Mirror Moshi 0.2.13: ignore the requested dtype for fresh adapters."""

    def get_lora_moshi(
        lm: nn.Module,
        *,
        lora_weights: str | None,
        lora_rank: int,
        lora_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
        fuse_lora: bool = False,
    ) -> nn.Module:
        assert lora_weights is None
        del dtype
        base_dtype = next(lm.parameters()).dtype
        _replace_frozen_linears(
            lm,
            lora_rank,
            lora_alpha,
            device=device,
            dtype=base_dtype,
        )
        return lm

    return SimpleNamespace(get_lora_moshi=get_lora_moshi)


def _fake_frozen_weight_lora_api() -> SimpleNamespace:
    def get_lora_moshi(
        lm: nn.Module,
        *,
        lora_weights: str | None,
        lora_rank: int,
        lora_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> nn.Module:
        assert lora_weights is None
        assert device == torch.device("cpu")
        assert dtype in (torch.float32, torch.bfloat16)
        for name, child in list(lm.named_children()):
            if isinstance(child, nn.Linear):
                setattr(
                    lm,
                    name,
                    FakeFrozenWeightLoRALinear(
                        child, lora_rank, lora_alpha, device, dtype
                    ),
                )
            else:
                _replace_frozen_linears(
                    child, lora_rank, lora_alpha, device=device, dtype=dtype
                )
        return lm

    return SimpleNamespace(get_lora_moshi=get_lora_moshi)


def _replace_frozen_linears(
    module: nn.Module,
    rank: int,
    alpha: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                FakeFrozenWeightLoRALinear(child, rank, alpha, device, dtype),
            )
        else:
            _replace_frozen_linears(
                child, rank, alpha, device=device, dtype=dtype
            )


class FakeLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_projection = nn.Linear(3, 5)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(5, 4), nn.Tanh()),
                nn.Linear(4, 2),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[1](self.blocks[0](self.input_projection(x)))


class FakeMimi(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Linear(3, 3), nn.Tanh())
        self.sample_rate = 24000
        self.frame_rate = 12.5
        self.num_codebooks = 16
        self.cardinality = 2048


class FakeTokenizer:
    def get_piece_size(self) -> int:
        return 48000

    def eos_id(self) -> int:
        return 2

    def pad_id(self) -> int:
        return 0


class FakeMoshi(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lm = FakeLM()
        self.mimi = nn.Sequential(nn.Linear(3, 3), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm(x) + self.mimi(x)[:, :2]


def _fresh_model() -> FakeMoshi:
    torch.manual_seed(5)
    return FakeMoshi()


def test_global_lora_wraps_every_lm_linear_and_freezes_everything_else() -> None:
    model = _fresh_model()
    expected_linears = sum(isinstance(layer, nn.Linear) for layer in model.lm.modules())

    result = modeling.insert_global_lora(
        model, rank=2, scaling=2.0, lora_api=_fake_lora_api()
    )

    assert result is model
    inventory = modeling.describe_lora_modules(model.lm)
    assert len(inventory) == expected_linears == 3
    assert {(item.in_features, item.out_features) for item in inventory} == {
        (3, 5),
        (5, 4),
        (4, 2),
    }
    assert all(item.rank == 2 and item.scaling == 2.0 for item in inventory)
    assert not any(modeling.describe_lora_modules(model.mimi))
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.mimi.parameters())
    modeling.assert_adapter_only_trainable(model)
    modeling.assert_zero_update_parity(model.lm)


def test_fp32_adapters_preserve_bf16_base_with_cpu_autocast() -> None:
    model = _fresh_model().to(dtype=torch.bfloat16)
    model = modeling.insert_global_lora(
        model,
        rank=2,
        scaling=2.0,
        lora_api=_fake_frozen_weight_lora_api(),
        adapter_dtype=torch.float32,
    )

    for _, wrapper, lora_a, lora_b in modeling._lora_modules(model.lm):
        assert lora_a.weight.dtype == torch.float32
        assert lora_b.weight.dtype == torch.float32
        assert (
            modeling._base_weight(modeling._base_linear(wrapper)).dtype
            == torch.bfloat16
        )

    base_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not name.endswith(modeling._ADAPTER_SUFFIXES)
    }
    adapter_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith(modeling._ADAPTER_SUFFIXES)
    ]
    adapters_before = [parameter.detach().clone() for parameter in adapter_parameters]
    optimizer = torch.optim.AdamW(
        adapter_parameters,
        lr=2e-6,
        weight_decay=0.0,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model.lm(torch.randn(4, 3, dtype=torch.bfloat16))
        assert output.dtype == torch.bfloat16
        output.square().mean().backward()
    assert all(parameter.grad is not None for parameter in adapter_parameters)
    assert all(parameter.grad.dtype == torch.float32 for parameter in adapter_parameters)
    modeling.assert_base_grad_absent(model)
    optimizer.step()
    assert any(
        not torch.equal(before, after)
        for before, after in zip(adapters_before, adapter_parameters)
    )
    for name, parameter in model.named_parameters():
        if not name.endswith(modeling._ADAPTER_SUFFIXES):
            assert torch.equal(base_before[name], parameter)
    for parameter in adapter_parameters:
        assert optimizer.state[parameter]["exp_avg"].dtype == torch.float32


def test_fp32_adapters_are_cast_even_when_moshi_ignores_dtype() -> None:
    model = _fresh_model().to(dtype=torch.bfloat16)
    model = modeling.insert_global_lora(
        model,
        rank=2,
        scaling=2.0,
        lora_api=_fake_ignoring_dtype_lora_api(),
        adapter_dtype=torch.float32,
    )

    for _, wrapper, lora_a, lora_b in modeling._lora_modules(model.lm):
        assert lora_a.weight.dtype == torch.float32
        assert lora_b.weight.dtype == torch.float32
        assert (
            modeling._base_weight(modeling._base_linear(wrapper)).dtype
            == torch.bfloat16
        )
    modeling.assert_adapter_only_trainable(model)
    modeling.assert_zero_update_parity(model.lm)


def test_frozen_weight_lora_zero_update_parity() -> None:
    model = modeling.insert_global_lora(
        _fresh_model(),
        rank=2,
        scaling=2.0,
        lora_api=_fake_frozen_weight_lora_api(),
    )
    modeling.assert_zero_update_parity(model.lm)
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if "frozen_W" in name or "frozen_b" in name
    )


def test_base_parameters_receive_no_gradients() -> None:
    model = modeling.insert_global_lora(
        _fresh_model(), rank=2, scaling=2.0, lora_api=_fake_lora_api()
    )
    model(torch.randn(4, 3)).square().mean().backward()

    modeling.assert_base_grad_absent(model)
    assert all(
        parameter.grad is not None
        for name, parameter in model.named_parameters()
        if name.endswith(modeling._ADAPTER_SUFFIXES)
    )


def test_adapter_only_state_dict_round_trip_and_key_validation() -> None:
    first = modeling.insert_global_lora(
        _fresh_model(), rank=2, scaling=2.0, lora_api=_fake_lora_api()
    )
    state = modeling.adapter_state_dict(first)
    assert state
    assert all(key.endswith(modeling._ADAPTER_SUFFIXES) for key in state)

    second = modeling.insert_global_lora(
        _fresh_model(), rank=2, scaling=2.0, lora_api=_fake_lora_api()
    )
    modeling.load_adapter_state_dict(second, state)
    second_state = modeling.adapter_state_dict(second)
    assert state.keys() == second_state.keys()
    for key in state:
        torch.testing.assert_close(state[key], second_state[key])

    with pytest.raises(ValueError, match="non-LoRA keys"):
        modeling.load_adapter_state_dict(first, {"lm.input_projection.weight": torch.ones(1)})

    incomplete = dict(state)
    incomplete.pop(next(iter(incomplete)))
    with pytest.raises(ValueError, match="do not match"):
        modeling.load_adapter_state_dict(second, incomplete)


class FakeCheckpointInfo:
    received: tuple[str, str, dict[str, Path]] | None = None
    loaded: "FakeLoadedParts | None" = None

    @classmethod
    def from_hf_repo(
        cls, repo: str, *, revision: str, **overrides: Path
    ) -> "FakeCheckpointInfo":
        cls.received = (repo, revision, overrides)
        cls.loaded = FakeLoadedParts()
        return cls.loaded

class FakeLoadedParts:
    def get_moshi(self, *, device: torch.device, dtype: torch.dtype) -> FakeLM:
        assert device.type == "cpu"
        assert dtype in (torch.float32, torch.bfloat16)
        return FakeLM().to(dtype=dtype)

    def get_mimi(self, *, device: torch.device) -> nn.Module:
        assert device.type == "cpu"
        return FakeMimi()

    def get_text_tokenizer(self) -> FakeTokenizer:
        return FakeTokenizer()


def _local_assets(tmp_path: Path) -> dict[str, Path]:
    assets = {}
    for name in ("moshi_weights", "mimi_weights", "tokenizer", "config_path"):
        path = tmp_path / name
        if name == "config_path":
            path.write_text(
                json.dumps(
                    {
                        "num_layers": 28,
                        "dim": 2048,
                        "num_heads": 16,
                        "depformer_num_layers": 6,
                        "depformer_dim": 1024,
                        "depformer_num_heads": 16,
                        "context": 3000,
                        "existing_text_padding_id": 3,
                        "existing_text_end_padding_id": 0,
                        "zero_token_id": -1,
                        "n_q": 32,
                        "dep_q": 16,
                        "card": 2048,
                        "text_card": 48000,
                        "output_codebooks": 16,
                        "delays": [0, 0, *([2] * 15), 0, *([2] * 15)],
                    }
                ),
                encoding="utf-8",
            )
        else:
            path.write_bytes(b"fake local asset")
        assets[name] = path
    return assets


def test_loader_uses_pinned_revision_local_overrides_and_freezes_mimi(
    tmp_path: Path,
) -> None:
    api = (SimpleNamespace(CheckpointInfo=FakeCheckpointInfo), _fake_lora_api())

    model = modeling.load_hibiki_zero_model(
        local_overrides=_local_assets(tmp_path),
        device="cpu",
        dtype="float32",
        rank=2,
        scaling=2.0,
        moshi_api=api,
    )

    assert FakeCheckpointInfo.received is not None
    repo, revision, overrides = FakeCheckpointInfo.received
    assert repo == modeling.HIBIKI_ZERO_REPO
    assert revision == modeling.SUPPORT_ASSETS_REVISION
    assert set(overrides) == {
        "moshi_weights",
        "mimi_weights",
        "tokenizer",
        "config_path",
    }
    assert all(isinstance(value, Path) and value.is_absolute() for value in overrides.values())
    assert not model.lm.training
    assert not model.mimi.training
    assert all(not parameter.requires_grad for parameter in model.mimi.parameters())
    modeling.assert_adapter_only_trainable(model)
    assert isinstance(model, modeling.LoadedHibiki)
    assert isinstance(model.lm, FakeLM)
    assert isinstance(model.tokenizer, FakeTokenizer)
    assert model.checkpoint_info is FakeCheckpointInfo.loaded
    assert model.asset_validation is not None
    assert model.asset_validation.unverified == ()
    assert set(modeling._EXPECTED_ASSET_VALUES) <= set(
        model.asset_validation.verified
    )
    assert model.asset_validation.verified["temporal_heads"] == (
        "config.num_heads",
    )
    assert model.asset_validation.verified["depth_heads"] == (
        "config.depformer_num_heads",
    )
    assert model.asset_validation.verified["delays.length"] == ("config.delays",)
    assert model.asset_validation.verified["target_audio_delays.max"] == (
        "config.delays[1:17]",
    )
    assert model.asset_validation.stream_builder_config == {
        "context": 3000,
        "existing_text_padding_id": 3,
        "existing_text_end_padding_id": 0,
        "zero_token_id": -1,
    }
    assert model.asset_validation.observed_tokenizer_ids == {
        "eos_id": 2,
        "pad_id": 0,
    }
    model.lm(torch.randn(2, 3)).square().mean().backward()
    modeling.assert_base_grad_absent(model)


def test_loader_uses_configured_local_checkpoint_repo_and_revision(
    tmp_path: Path,
) -> None:
    api = (SimpleNamespace(CheckpointInfo=FakeCheckpointInfo), _fake_lora_api())
    modeling.load_hibiki_zero_model(
        local_overrides=_local_assets(tmp_path),
        base_checkpoint_repo="example/custom-hibiki",
        base_checkpoint_revision="local-approved-revision",
        device="cpu",
        dtype="float32",
        rank=2,
        scaling=2.0,
        moshi_api=api,
    )

    assert FakeCheckpointInfo.received is not None
    repo, revision, overrides = FakeCheckpointInfo.received
    assert (repo, revision) == ("example/custom-hibiki", "local-approved-revision")
    assert len(overrides) == 4


def test_loader_uses_fp32_adapter_dtype_over_bf16_base(tmp_path: Path) -> None:
    model = modeling.load_hibiki_zero_model(
        local_overrides=_local_assets(tmp_path),
        device="cpu",
        dtype="bfloat16",
        adapter_dtype="float32",
        rank=2,
        scaling=2.0,
        moshi_api=(
            SimpleNamespace(CheckpointInfo=FakeCheckpointInfo),
            _fake_lora_api(),
        ),
    )

    for _, wrapper, lora_a, lora_b in modeling._lora_modules(model.lm):
        assert modeling._base_weight(modeling._base_linear(wrapper)).dtype is torch.bfloat16
        assert lora_a.weight.dtype is torch.float32
        assert lora_b.weight.dtype is torch.float32


def test_loader_rejects_missing_or_nonlocal_assets_before_loading(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local overrides"):
        modeling.load_hibiki_zero_model(
            local_overrides={"moshi_weights": tmp_path / "missing"},
            moshi_api=(SimpleNamespace(CheckpointInfo=FakeCheckpointInfo), _fake_lora_api()),
        )

    assets = _local_assets(tmp_path)
    assets["tokenizer"] = tmp_path / "not-present"
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        modeling.load_hibiki_zero_model(
            local_overrides=assets,
            moshi_api=(SimpleNamespace(CheckpointInfo=FakeCheckpointInfo), _fake_lora_api()),
        )


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda config: config.update(n_q=31), "n_q"),
        (lambda config: config.update(num_layers=27), "temporal_layers"),
        (lambda config: config.update(dim=1024), "temporal_dim"),
        (lambda config: config.update(num_heads=8), "temporal_heads"),
        (lambda config: config.update(depformer_num_layers=5), "depth_layers"),
        (lambda config: config.update(depformer_dim=512), "depth_dim"),
        (lambda config: config.update(depformer_num_heads=8), "depth_heads"),
        (lambda config: config.update(context=3001), "context"),
        (
            lambda config: config.update(existing_text_padding_id=4),
            "existing_text_padding_id",
        ),
        (
            lambda config: config.update(existing_text_end_padding_id=1),
            "existing_text_end_padding_id",
        ),
        (lambda config: config.update(zero_token_id=0), "zero_token_id"),
        (lambda config: config.update(delays=[0] * 32), "delays.length"),
        (
            lambda config: config["delays"].__setitem__(4, 3),
            "target_audio_delays.max",
        ),
    ],
)
def test_loader_rejects_config_architecture_mismatch(
    tmp_path: Path, mutator, message: str
) -> None:
    assets = _local_assets(tmp_path)
    config = json.loads(assets["config_path"].read_text(encoding="utf-8"))
    mutator(config)
    assets["config_path"].write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        modeling.load_hibiki_zero_model(
            local_overrides=assets,
            device="cpu",
            dtype="float32",
            rank=2,
            scaling=2.0,
            moshi_api=(
                SimpleNamespace(CheckpointInfo=FakeCheckpointInfo),
                _fake_lora_api(),
            ),
        )


def test_stream_builder_defaults_are_reported_and_zero_token_is_not_guessed(
    tmp_path: Path,
) -> None:
    assets = _local_assets(tmp_path)
    config = json.loads(assets["config_path"].read_text(encoding="utf-8"))
    config.pop("existing_text_padding_id")
    config.pop("existing_text_end_padding_id")
    config.pop("zero_token_id")
    assets["config_path"].write_text(json.dumps(config), encoding="utf-8")

    loaded = modeling.load_hibiki_zero_model(
        local_overrides=assets,
        device="cpu",
        dtype="float32",
        rank=2,
        scaling=2.0,
        moshi_api=(
            SimpleNamespace(CheckpointInfo=FakeCheckpointInfo),
            _fake_lora_api(),
        ),
    )

    assert loaded.asset_validation is not None
    assert loaded.asset_validation.stream_builder_config == {
        "context": 3000,
        "existing_text_padding_id": 3,
        "existing_text_end_padding_id": 0,
    }
    assert loaded.asset_validation.verified["existing_text_padding_id"] == (
        "moshi==0.2.13 default (config omitted)",
    )
    assert loaded.asset_validation.verified["existing_text_end_padding_id"] == (
        "moshi==0.2.13 default (config omitted)",
    )
    assert "zero_token_id" in loaded.asset_validation.unverified


def test_tokenizer_ids_are_checked_or_reported_unverified(tmp_path: Path) -> None:
    config_path = _local_assets(tmp_path)["config_path"]

    class TokenizerWithoutIds:
        def get_piece_size(self) -> int:
            return 48000

    loaded = modeling.LoadedHibiki(
        checkpoint_info=None,
        lm=FakeLM(),
        mimi=FakeMimi(),
        tokenizer=TokenizerWithoutIds(),
        config_path=config_path,
    )
    report = modeling.validate_loaded_hibiki_assets(loaded)
    assert "tokenizer.eos_id" in report.unverified
    assert "tokenizer.pad_id" in report.unverified
    assert report.observed_tokenizer_ids == {}

    class OutOfRangeTokenizer(FakeTokenizer):
        def pad_id(self) -> int:
            return 48000

    loaded.tokenizer = OutOfRangeTokenizer()
    with pytest.raises(ValueError, match="pad_id 48000 is outside"):
        modeling.validate_loaded_hibiki_assets(loaded)


def test_empty_moshi_conditioning_is_cleared_but_real_conditioning_is_kept():
    empty_fuser = SimpleNamespace(has_conditions=False)
    empty_provider = SimpleNamespace(conditioners={})
    lm = SimpleNamespace(fuser=empty_fuser, condition_provider=empty_provider)

    modeling._clear_empty_conditioning(lm)

    assert lm.fuser is None
    assert lm.condition_provider is None

    real_fuser = SimpleNamespace(has_conditions=True)
    real_provider = SimpleNamespace(conditioners={"speaker": object()})
    lm = SimpleNamespace(fuser=real_fuser, condition_provider=real_provider)
    modeling._clear_empty_conditioning(lm)
    assert lm.fuser is real_fuser
    assert lm.condition_provider is real_provider


def test_moshi_lora_helper_is_resolved_from_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    loaders = SimpleNamespace(
        CheckpointInfo=FakeCheckpointInfo,
        get_lora_moshi=_fake_lora_api().get_lora_moshi,
    )
    imported: list[str] = []

    def fake_import(name: str) -> SimpleNamespace:
        imported.append(name)
        assert name == "moshi.models.loaders"
        return loaders

    monkeypatch.setattr(modeling.importlib.metadata, "version", lambda name: "0.2.13")
    monkeypatch.setattr(modeling.importlib, "import_module", fake_import)

    assert modeling._import_moshi_api() is loaders
    assert imported == ["moshi.models.loaders"]


def test_exact_moshi_api_integration_when_dependency_is_installed() -> None:
    pytest.importorskip("moshi")
    try:
        version = importlib.metadata.version("moshi")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("Moshi distribution metadata is unavailable.")
    if version != modeling.MOSHI_VERSION:
        pytest.skip(f"Exact Moshi integration requires {modeling.MOSHI_VERSION}.")

    loaders = modeling._import_moshi_api()
    assert hasattr(loaders.CheckpointInfo, "from_hf_repo")
    assert callable(loaders.get_lora_moshi)
    assert "config_path" in inspect.signature(
        loaders.CheckpointInfo.from_hf_repo
    ).parameters
    lora_parameters = inspect.signature(loaders.get_lora_moshi).parameters
    assert {"device", "dtype"} <= set(lora_parameters)
