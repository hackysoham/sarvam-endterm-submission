"""Optional Weights & Biases logging and train-vs-validation loss curves.

W&B is opt-in (``wandb.enabled: true``). Authenticate once on the machine with
``wandb login`` (stored in ~/.netrc) or ``WANDB_API_KEY`` in the environment;
never put the key in the config or on a command line. ``wandb.mode: offline``
writes runs locally for a later ``wandb sync``.

The curve PNG is produced from the run's own JSONL logs, so it works with or
without W&B.
"""

from __future__ import annotations

import os
import json
import math
from pathlib import Path
from typing import Any, Mapping

_WANDB_KEYS = {"enabled", "project", "entity", "run_name", "mode", "tags", "group"}


class Tracker:
    """No-op unless W&B is enabled in config."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        run_id: str,
        output_dir: Path,
        enabled: bool | None = None,
    ) -> None:
        section = dict(config.get("wandb") or {})
        self.enabled = bool(section.get("enabled", False)) if enabled is None else enabled
        self._run = None
        if not self.enabled:
            return
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - dependency is locked
            raise RuntimeError("wandb.enabled is true but the wandb package is missing") from exc
        self._wandb = wandb
        output_dir.mkdir(parents=True, exist_ok=True)
        self._run = wandb.init(
            project=str(section.get("project") or "sarvam-s2st-lora"),
            entity=section.get("entity") or None,
            name=section.get("run_name") or f"{config.get('experiment', {}).get('name', 'run')}-{run_id[:8]}",
            group=section.get("group") or None,
            tags=list(section.get("tags") or []),
            id=run_id,
            resume="allow",
            mode=os.environ.get("WANDB_MODE") or str(section.get("mode") or "online"),
            dir=str(output_dir),
            config=_public_config(config),
        )
        self._run.define_metric("global_step")
        self._run.define_metric("*", step_metric="global_step")

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        if self._run is None:
            return
        payload = {key: value for key, value in metrics.items() if _loggable(value)}
        payload["global_step"] = int(step)
        self._run.log(payload)

    def log_image(self, key: str, path: Path, *, step: int) -> None:
        if self._run is None or not Path(path).is_file():
            return
        self._run.log({key: self._wandb.Image(str(path)), "global_step": int(step)})

    def summary(self, values: Mapping[str, Any]) -> None:
        if self._run is None:
            return
        for key, value in values.items():
            if _loggable(value):
                self._run.summary[key] = value

    @property
    def url(self) -> str | None:
        return getattr(self._run, "url", None) if self._run is not None else None

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None


def _loggable(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return isinstance(value, str)


def _public_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Config for W&B: drop the local config path; it holds no credentials."""
    return json.loads(
        json.dumps({k: v for k, v in config.items() if not str(k).startswith("_")}, default=str)
    )


def step_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one train.jsonl record into W&B scalar names."""
    metrics: dict[str, Any] = {
        "train/total_loss": record.get("total_loss"),
        "train/text_loss": record.get("text_loss"),
        "train/audio_loss": record.get("audio_loss"),
        "train/native_total_loss": record.get("native_total_loss"),
        "train/native_text_loss": record.get("native_text_loss"),
        "train/critical_text_loss": record.get("critical_text_loss"),
        "train/content_kl": record.get("content_kl"),
        "train/learning_rate": record.get("learning_rate"),
        "train/grad_norm": record.get("grad_norm"),
        "train/epoch": record.get("epoch"),
        "train/augmented_fraction": record.get("augmented_fraction"),
    }
    for index, value in enumerate(record.get("codebook_losses") or []):
        metrics[f"train_codebook/cb{index:02d}"] = value
    timings = record.get("timings_seconds") or {}
    metrics["perf/step_seconds"] = timings.get("step_total")
    throughput = record.get("throughput") or {}
    metrics["perf/audio_seconds_per_second"] = throughput.get("audio_seconds_per_second")
    memory = record.get("memory_bytes") or {}
    if memory.get("peak_allocated") is not None:
        metrics["perf/peak_allocated_gb"] = memory["peak_allocated"] / 1e9
    return metrics


def validation_metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    metrics = {
        "val/total_loss": record.get("total_loss"),
        "val/text_loss": record.get("text_loss"),
        "val/audio_loss": record.get("audio_loss"),
        "val/native_total_loss": record.get("native_total_loss"),
        "val/native_text_loss": record.get("native_text_loss"),
        "val/critical_text_loss": record.get("critical_text_loss"),
    }
    for index, value in enumerate(record.get("codebook_losses") or []):
        metrics[f"val_codebook/cb{index:02d}"] = value
    return metrics


def _read_jsonl(path: Path, run_id: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("run_id") == run_id and not row.get("dry_run", False):
            rows.append(row)
    return rows


def _metric(row: Mapping[str, Any], key: str, fallback: str) -> Any:
    value = row.get(key)
    return row[fallback] if value is None else value


def _ema(values: list[float], alpha: float) -> list[float]:
    smoothed, current = [], None
    for value in values:
        current = value if current is None else alpha * value + (1 - alpha) * current
        smoothed.append(current)
    return smoothed


def plot_loss_curves(output_dir: str | Path, run_id: str) -> Path | None:
    """Write ``curves/loss_curves.png``: train (raw + EMA) vs validation loss."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    train_rows = _read_jsonl(output_dir / "logs" / "train.jsonl", run_id)
    val_rows = _read_jsonl(output_dir / "logs" / "validation.jsonl", run_id)
    if not train_rows and not val_rows:
        return None
    # A resumed run may re-log steps; keep the last record per step.
    train_by_step = {int(row["global_step"]): row for row in train_rows}
    val_by_step = {int(row["global_step"]): row for row in val_rows}
    train_steps = sorted(train_by_step)
    val_steps = sorted(val_by_step)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    panels = (
        ("native_total_loss", "total_loss", "Total loss (native objective)"),
        ("native_text_loss", "text_loss", "Text loss (native objective)"),
        ("audio_loss", "audio_loss", "Audio loss"),
    )
    for axis, (key, fallback, title) in zip(axes.flat, panels):
        if train_steps:
            values = [float(_metric(train_by_step[s], key, fallback)) for s in train_steps]
            axis.plot(train_steps, values, color="#4C72B0", alpha=0.25, linewidth=1, label="train (per step)")
            axis.plot(train_steps, _ema(values, 0.1), color="#4C72B0", linewidth=2, label="train (EMA 0.1)")
        if val_steps:
            axis.plot(
                val_steps,
                [float(_metric(val_by_step[s], key, fallback)) for s in val_steps],
                color="#DD8452",
                marker="o",
                linewidth=2,
                label="validation",
            )
        if key == "native_text_loss":
            critical = [
                (s, val_by_step[s].get("critical_text_loss"))
                for s in val_steps
                if val_by_step[s].get("critical_text_loss") is not None
            ]
            if critical:
                axis.plot(
                    [s for s, _ in critical],
                    [float(v) for _, v in critical],
                    color="#8172B3",
                    marker="s",
                    linestyle="--",
                    label="validation, numbers/negation tokens",
                )
        axis.set_title(title)
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    lr_axis = axes.flat[3]
    if train_steps:
        lr_axis.plot(train_steps, [float(train_by_step[s]["learning_rate"]) for s in train_steps], color="#55A868")
        lr_axis.set_ylabel("learning rate", color="#55A868")
        norms = [train_by_step[s].get("grad_norm") for s in train_steps]
        if any(n is not None for n in norms):
            norm_axis = lr_axis.twinx()
            norm_axis.plot(
                [s for s, n in zip(train_steps, norms) if n is not None],
                [float(n) for n in norms if n is not None],
                color="#C44E52",
                alpha=0.5,
            )
            norm_axis.set_ylabel("grad norm (pre-clip)", color="#C44E52")
    lr_axis.set_title("Learning rate / gradient norm")
    lr_axis.set_xlabel("optimizer step")
    lr_axis.grid(alpha=0.3)
    figure.suptitle(f"Train vs validation convergence — run {run_id[:8]}")

    destination = output_dir / "curves" / "loss_curves.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=120)
    plt.close(figure)
    return destination


def plot_run_comparison(
    runs: Mapping[str, tuple[str | Path, str]], destination: str | Path
) -> Path:
    """Overlay validation curves of several runs: {label: (output_dir, run_id)}.

    Uses the native (unweighted) losses so runs with different objectives are
    comparable, plus the unweighted loss on numbers/negation tokens.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("native_total_loss", "total_loss", "Validation total loss (native)"),
        ("native_text_loss", "text_loss", "Validation text loss (native)"),
        ("critical_text_loss", "critical_text_loss", "Validation loss on numbers/negation tokens"),
        ("audio_loss", "audio_loss", "Validation audio loss"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for label, (output_dir, run_id) in runs.items():
        rows = _read_jsonl(Path(output_dir) / "logs" / "validation.jsonl", run_id)
        by_step = {int(row["global_step"]): row for row in rows}
        steps = sorted(by_step)
        for axis, (key, fallback, title) in zip(axes.flat, panels):
            points = [
                (step, _metric(by_step[step], key, fallback))
                for step in steps
                if _metric(by_step[step], key, fallback) is not None
            ]
            if points:
                axis.plot([p for p, _ in points], [float(v) for _, v in points], marker="o", label=label)
            axis.set_title(title)
            axis.set_xlabel("optimizer step")
            axis.grid(alpha=0.3)
    for axis in axes.flat:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    figure.suptitle("Run comparison (validation)")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=120)
    plt.close(figure)
    return destination
