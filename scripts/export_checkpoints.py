"""Export named checkpoint sources in provider registration order for offline lookup."""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from medmlx_core.weights import pinned_revision, weights_repo

from nnunet_mlx.named_models import CheckpointSource
from nnunet_mlx.named_models._hub import HubModel, MultiChannelHubModel, NamedModel

PROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
PREFIX = "MIC-DKFZ/nnUNet_"


def hub_source(model: NamedModel) -> CheckpointSource:
    """Use the same dataset, channel order and weight mapping as inference."""
    repo = weights_repo(model.model_id)
    if not repo or not repo.startswith(PREFIX):
        raise ValueError(f"{model.model_id}: expected a DKFZ checkpoint")
    if isinstance(model, HubModel):
        channels: tuple[str, ...] = (model.channel_label or model.channel,)
    else:
        if model.channel_labels.keys() - set(model.channel_keys):
            raise ValueError(f"{model.model_id}: unknown channel label")
        channels = tuple(model.channel_labels.get(key, raw) for key, raw in model.channels)
    return CheckpointSource(
        id=repo.removeprefix(PREFIX),
        label=model.checkpoint_label or model.label.removeprefix("nnU-Net "),
        dataset=model.dataset,
        input_channels=channels,
        asset_hint=f"Automatic fold_all download. {model.asset_note}",
    )


def export() -> str:
    """Build one row per named runner. The generic folder runner has no fixed source."""
    entries: dict[str, str] = tomllib.loads(PROJECT.read_text())["project"]["entry-points"][
        "medmlx.models"
    ]
    rows: list[str] = []
    seen: set[str] = set()
    for name, target in entries.items():
        if name == "nnunet":
            continue
        module_name, attribute = target.split(":")
        module = import_module(module_name)
        owner, _, member = attribute.rpartition(".")
        holder: object = getattr(module, owner) if owner else module
        declaration = getattr(holder, member)
        if declaration["id"] != name:
            raise ValueError(f"{name}: entry point and declaration disagree")
        source: CheckpointSource
        # A table entry owns its declaration; a module keeps its model in _model.
        model = holder if owner else getattr(module, "_model", None)
        if isinstance(model, (HubModel, MultiChannelHubModel)):
            source = hub_source(model)
        else:
            source = module.SOURCE
        if source.id in seen:
            raise ValueError(f"{name}: duplicate checkpoint {source.id}")
        seen.add(source.id)
        row = asdict(source)
        row["model_id"] = name
        if source.source_url is None:
            repo = weights_repo(name)
            revision = pinned_revision(name)
            if not repo or not revision:
                raise ValueError(f"{name}: missing pinned weight source")
            row["source_url"] = f"https://huggingface.co/{repo}"
            row["asset_hint"] = source.asset_hint.format(revision=revision[:8])
        rows.append(json.dumps(row, ensure_ascii=False))
    return "[\n" + ",\n".join(rows) + "\n]\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    catalog = export()
    if args.check:
        if args.path.read_text(encoding="utf-8") != catalog:
            parser.error(f"{args.path} is stale. Run make catalog in medmlx.")
    else:
        args.path.write_text(catalog, encoding="utf-8")


if __name__ == "__main__":
    main()
