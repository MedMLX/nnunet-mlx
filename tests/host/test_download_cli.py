"""Download CLI contracts at the real shared-cache and Hub boundaries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import pytest

from nnunet_mlx.cli import main

pytestmark = pytest.mark.host

# The liver bundle revision in the released README; no weights are fetched here.
REVISION = "efdb43a4944f5e9deb7890b8a122218972685fee"


# Each model's pinned Hub commit; a cache marked with another commit is not complete.
@pytest.mark.parametrize(("model_id", "repo", "revision"), [
    ("nnunet-liver", "MedMLX--nnunet-liver-mlx", REVISION),
    ("nnunet-autopet", "MedMLX--nnunet-autopet-mlx", "64e9347665d1a5c17b3b0a3417569f3f23cbb17c"),
    ("nnunet-pancreas", "MedMLX--nnunet-pancreas-mlx", "d343c069000c65e20bf74cb8cba3f4867cbcb557"),
    ("nnunet-brats2021", "MedMLX--nnunet-brats-mlx", "5c409d77a739d32d64fd06f15e51616fbc599212"),
])
def test_download_reuses_the_selected_model_cache_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    model_id: str, repo: str, revision: str,
) -> None:
    """Both output formats identify the requested completed bundle without network IO."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    folder = tmp_path / model_id / repo
    folder.mkdir(parents=True)
    (folder / ".medmlx-revision").write_text(revision + "\n", encoding="utf-8")

    def offline() -> None:
        raise AssertionError("a completed cache must not contact the Hub")

    monkeypatch.setattr(import_module("huggingface_hub"), "HfApi", offline)
    assert main(["download", model_id, "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "model_id": model_id, "weights_path": str(folder), "weights_revision": revision,
    }
    assert main(["download", model_id]) == 0
    assert capsys.readouterr().out == str(folder) + "\n"


@dataclass(frozen=True)
class HubModelInfo:
    sha: str = REVISION
    # No file metadata: a partial cache cannot be adopted, so a retry downloads.
    siblings: tuple[object, ...] = ()


class HubApi:
    def model_info(
        self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False,
    ) -> HubModelInfo:
        assert repo_id == "MedMLX/nnunet-liver-mlx"
        return HubModelInfo()


def test_download_reports_interruptions_and_records_only_a_completed_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed Hub transfer is a CLI error; retry resumes and records its exact revision."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    hub = import_module("huggingface_hub")
    monkeypatch.setattr(hub, "HfApi", HubApi)
    interrupted = True

    def snapshot_download(
        repo_id: str, *, revision: str, local_dir: Path, force_download: bool,
        tqdm_class: type[object], allow_patterns: list[str] | None = None,
    ) -> str:
        assert repo_id == "MedMLX/nnunet-liver-mlx"
        assert revision == REVISION
        assert force_download is False
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "plans.json").write_text('{"fixture": "download CLI"}', encoding="utf-8")
        if interrupted:
            raise OSError("simulated interrupted transfer")
        return str(local_dir)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    folder = tmp_path / "nnunet-liver" / "MedMLX--nnunet-liver-mlx"
    assert main(["download", "nnunet-liver", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    failure = json.loads(captured.err.splitlines()[-1])
    assert failure["error"]["message"] == (
        "Could not download MedMLX/nnunet-liver-mlx: simulated interrupted transfer"
    )
    assert not (folder / ".medmlx-revision").exists()

    interrupted = False
    assert main(["download", "nnunet-liver", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "model_id": "nnunet-liver", "weights_path": str(folder), "weights_revision": REVISION,
    }
    assert (folder / ".medmlx-revision").read_text(encoding="utf-8") == REVISION + "\n"
    assert json.loads((folder / "plans.json").read_text(encoding="utf-8")) == {
        "fixture": "download CLI",
    }


@pytest.mark.parametrize("model_id", ["mrsegmentator", "swin-unetr"])
def test_download_rejects_manual_and_other_runtime_models_before_creating_a_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    model_id: str,
) -> None:
    """Reject IDs outside the runtime's download list before contacting the Hub."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(cache))

    def unexpected_network() -> None:
        raise AssertionError("unsupported model IDs must be rejected before a download")

    monkeypatch.setattr(import_module("huggingface_hub"), "HfApi", unexpected_network)
    assert main(["download", model_id]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    message = json.loads(captured.err)["error"]["message"]
    assert message == (
        f"'{model_id}' is not one of 'nnunet-liver', 'nnunet-autopet', "
        "'nnunet-pancreas', 'nnunet-brats2021', 'nnunet-hepaticvessel', 'nnunet-veela', "
        "'nnunet-atlas2023-liver', 'nnunet-aortaseg2024', 'nnunet-panorama', "
        "'nnunet-kits2023', 'nnunet-kipa2022', 'nnunet-topcow2024', 'nnunet-parse2022', "
        "'nnunet-spider', 'nnunet-mnms', 'nnunet-imagecas', 'nnunet-isles2022', "
        "'nnunet-mama-mia', 'nnunet-lidc-idri', 'nnunet-msd-lung', 'nnunet-atm2022', "
        "'nnunet-aeropath', 'nnunet-ribfrac', 'nnunet-cirrmri600', 'nnunet-lld-mmri', "
        "'nnunet-trials2025-task3', 'nnunet-mre-bowel', 'nnunet-msd-colon', "
        "'nnunet-nci-isbi2013', 'nnunet-msd-prostate', 'nnunet-fedbca', "
        "'nnunet-cc-tumor-heterogeneity', 'nnunet-adrenal-acc-ki67', "
        "'nnunet-brain-mets-lung-mri', 'nnunet-brats2024-men-rt', 'nnunet-brats2024-gli', "
        "'nnunet-brats2024-met', 'nnunet-wmh2017', 'nnunet-crossmoda2022-cet1', "
        "'nnunet-tom500', 'nnunet-toothfairy2', 'nnunet-pddca', 'nnunet-emidec', "
        "'nnunet-soft-tissue-sarcoma', 'nnunet-msd-hippocampus', 'nnunet-acdc', "
        "'nnunet-aiib2023', 'nnunet-amos2022', 'nnunet-atlas2022-stroke', "
        "'nnunet-atriaseg2018', 'nnunet-autopet2023', 'nnunet-brats2024-africa', "
        "'nnunet-brats2024-goat', 'nnunet-brats2024-ped', 'nnunet-btcv', "
        "'nnunet-care2025-whs', 'nnunet-chaos-mri', 'nnunet-covid-19-20', "
        "'nnunet-ctspine1k', 'nnunet-curvas', 'nnunet-duke-liver', "
        "'nnunet-enhance-pet-1-6k-ct', 'nnunet-flare2022', 'nnunet-hanseg-ct', "
        "'nnunet-kits2019', 'nnunet-kits2021', 'nnunet-mouse-tumor-ct', "
        "'nnunet-mrbrains2018', 'nnunet-msd-braintumour', 'nnunet-msd-heart', "
        "'nnunet-msd-spleen', 'nnunet-nih-pancreas-ct', 'nnunet-nsclc-radiomics', "
        "'nnunet-promise12', 'nnunet-segthor', 'nnunet-toothfairy3', "
        "'nnunet-upenn-gbm', 'nnunet-verse2019', 'nnunet-verse2020', 'nnunet-word'."
    )
    assert not cache.exists()
