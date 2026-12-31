"""Upstream label semantics and request rejection for the released models."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from pkgutil import resolve_name
from typing import cast

import medmlx_core.weights as core_weights
import numpy as np
import pytest
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError

from nnunet_mlx import medmlx
from nnunet_mlx.errors import ContractError
from nnunet_mlx.named_models import autopet, brats, dkfz, liver, mrsegmentator, pancreas
from nnunet_mlx.named_models._hub import HubModel, MultiChannelHubModel

pytestmark = pytest.mark.host

ROOT = Path(__file__).resolve().parents[2]
LABEL_FIXTURE = json.loads(
    (ROOT / "tests" / "fixtures" / "upstream_dataset_labels.json").read_text(encoding="utf-8")
)
LABEL_CASES = cast(list[dict[str, object]], LABEL_FIXTURE["cases"])

RUNNERS: dict[str, Callable[..., object]] = {
    "liver": liver.run,
    "autopet": autopet.run,
    "pancreas": pancreas.run,
    "brats": brats.run,
    "mrsegmentator": mrsegmentator.run,
}
# One case per rejection category; the categories a runner has no argument for are absent.
REJECTIONS: dict[str, dict[str, dict[str, object]]] = {
    "liver": {"out-of-range": {"step_fraction": 0}, "non-bool": {"use_mirroring": "false"}},
    "autopet": {"out-of-range": {"images": 1}, "non-bool": {"overwrite": "false"}},
    "pancreas": {
        "out-of-range": {"fold": -1}, "non-bool": {"use_mirroring": "false"},
        "corrupt": {}, "4d": {}, "nonfinite": {}, "existing-output": {"existing": True},
    },
    "brats": {"out-of-range": {"fold": 5}, "non-bool": {"use_mirroring": "false"}},
    "mrsegmentator": {"out-of-range": {"fold": 5}, "non-bool": {"fast": "false"}},
}
CASES = [
    (runner, category, changes)
    for runner, specific in REJECTIONS.items()
    for category, changes in {
        **specific,
        # Shared code checks these for one image path and for a channel mapping.
        **({"bad-suffix": {"image": "case_0000.png"}, "existing-output": {"existing": True}}
           if runner in {"liver", "brats"} else {}),
    }.items()
]


@pytest.mark.parametrize("case", LABEL_CASES, ids=[str(case["name"]) for case in LABEL_CASES])
def test_dataset_labels_follow_upstream(case: dict[str, object]) -> None:
    """Match dataset class and region labels to upstream semantics."""
    dataset_json = cast(Mapping[str, object], case["dataset_json"])
    unsupported = {
        "decimal_strings_and_ignore",
        "unsorted_with_rejected_values",
        "no_labels",
        "labels_not_mapping",
    }
    if case["name"] in unsupported:
        with pytest.raises(ContractError):
            medmlx.dataset_labels(dataset_json)
        return
    assert medmlx.dataset_labels(dataset_json) == case["labels"]


@pytest.mark.parametrize(
    ("runner", "category", "changes"), CASES, ids=[f"{r}-{c}" for r, c, _ in CASES]
)
def test_runner_rejects_bad_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: str,
    category: str,
    changes: dict[str, object],
) -> None:
    """Reject each category of bad request; omitted weights are never downloaded first."""

    def download(model_id: str, **_options: object) -> Path:
        """Fail if a runner reaches its weights download before rejecting the request."""
        raise AssertionError(f"downloaded {model_id} before rejecting {category}")

    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr(core_weights, "weights_dir", download)
    nib = import_module("nibabel")
    (tmp_path / "case_0000.png").write_bytes(b"wrong suffix")
    scan = tmp_path / "case_0000.nii.gz"
    if category == "corrupt":
        scan.write_bytes(b"corrupt")
    else:
        shape = (3, 4, 5, 2) if category == "4d" else (3, 4, 5)
        data = np.ones(shape, dtype=np.float32)
        if category == "nonfinite":
            data.flat[0] = np.nan
        nib.save(nib.Nifti1Image(data, np.eye(4)), scan)
    arguments = dict(changes)
    image = str(tmp_path / cast(str, arguments.pop("image", "case_0000.nii.gz")))
    count = cast(int, arguments.pop("images", 2))
    output = tmp_path / "out"
    arguments["output_dir"] = str(output)
    if runner == "autopet":
        arguments["image_paths"] = dict(zip(autopet.CHANNELS, [image] * count, strict=False))
    elif runner == "brats":
        arguments["image_paths"] = dict.fromkeys(brats.CHANNELS, image)
    else:
        arguments["image_path"] = image
    if arguments.pop("existing", False):
        output.mkdir()
        (output / "mask.nii.gz").write_bytes(b"keep")
    with pytest.raises(InvalidInputError):
        RUNNERS[runner](**arguments)


@pytest.mark.parametrize(("load", "options"), [
    (liver.load_model, {"step_fraction": 0}),
    (autopet.load_model, {"step_fraction": 1.1}),
    (pancreas.load_model, {"fold": -1}),
    (brats.load_model, {"fold": 5}),
    (mrsegmentator.load_model, {"fast": "false"}),
])
def test_cohort_checks_options_before_resolving_weights(
    load: Callable[..., object], options: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_resolution(*_args: object) -> Path:
        raise AssertionError("resolved weights before validating model options")

    module = import_module(load.__module__)
    monkeypatch.setattr(module, "model_folder", unexpected_resolution)
    with pytest.raises(InvalidInputError):
        load(**options)


RUNNER_CHANNELS: dict[str, tuple[str, ...]] = {
    "liver": ("image",),
    "autopet": autopet.CHANNELS,
    "pancreas": ("image",),
    "brats": brats.CHANNELS,
    "mrsegmentator": ("image",),
}
MISSING_MODALITY_CASES = [
    (runner, missing)
    for runner, channels in RUNNER_CHANNELS.items()
    for missing in range(len(channels))
]


@pytest.mark.parametrize(
    ("runner", "missing"),
    MISSING_MODALITY_CASES,
    ids=[f"{runner}-ch{missing}" for runner, missing in MISSING_MODALITY_CASES],
)
def test_missing_modality_fails_before_weight_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: str,
    missing: int,
) -> None:
    """Reject a missing modality anywhere in channel order before resolving weights."""
    run = RUNNERS[runner]
    channels = RUNNER_CHANNELS[runner]

    def resolve_weights(*_args: object, **_options: object) -> Path:
        """Any call would consult the weights cache before checking the case."""
        raise AssertionError("the runner reached weight resolution for an invalid case")

    monkeypatch.setattr(import_module(run.__module__), "model_folder", resolve_weights)
    images = {
        key: tmp_path / f"case_{number:04d}.nii.gz" for number, key in enumerate(channels)
    }
    for number, path in enumerate(images.values()):
        if number != missing:
            path.touch()
    arguments: dict[str, object] = {"output_dir": tmp_path / "output"}
    if runner in {"autopet", "brats"}:
        arguments["image_paths"] = images
    else:
        arguments["image_path"] = images["image"]
    with pytest.raises(InvalidInputError):
        run(**arguments)
    assert not (tmp_path / "output").exists()


def test_autopet_models_require_quantitative_fdg_pet() -> None:
    for declaration in (autopet.MODEL, dkfz.autopet2023.declaration):
        inputs = declaration.get("input_requirements")
        assert inputs and inputs[0]["images"] == {
            "image_paths.ct": {"modality": "CT", "units": "HU"},
            "image_paths.pet": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
        }


def test_every_entry_point_reaches_its_own_model() -> None:
    """Table references derive from model IDs, and every table entry is registered."""
    registered: set[str] = set()
    for entry in distribution("nnunet-mlx").entry_points.select(group="medmlx.models"):
        declaration = cast(ModelDeclaration, entry.load())
        assert declaration["id"] == entry.name
        run, cohort = declaration.get("run"), declaration.get("cohort")
        assert run is not None and cohort is not None
        methods = resolve_name(run), resolve_name(cohort)
        owner = getattr(methods[0], "__self__", None)
        if isinstance(owner, (HubModel, MultiChannelHubModel)):
            assert owner.model_id == entry.name
            assert methods == (owner.run, owner.load_model)
        if entry.module == dkfz.__name__:
            assert owner is getattr(dkfz, entry.attr.split(".")[0])
            registered.add(entry.name)
    assert registered == {
        model.model_id for model in vars(dkfz).values()
        if isinstance(model, (HubModel, MultiChannelHubModel))
    }
