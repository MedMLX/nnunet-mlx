"""Download named model bundles through the shared MedMLX cache."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Annotated

import typer
from medmlx_core.errors import MissingDependencyError
from medmlx_core.weights import weights_dir, weights_revision

from nnunet_mlx.errors import ContractError


class DownloadModel(StrEnum):
    """This runtime's named models with automatic weight downloads."""

    LIVER = "nnunet-liver"
    AUTOPET = "nnunet-autopet"
    PANCREAS = "nnunet-pancreas"
    BRATS = "nnunet-brats2021"
    HEPATICVESSEL = "nnunet-hepaticvessel"
    VEELA = "nnunet-veela"
    ATLAS2023_LIVER = "nnunet-atlas2023-liver"
    AORTASEG2024 = "nnunet-aortaseg2024"
    PANORAMA = "nnunet-panorama"
    KITS2023 = "nnunet-kits2023"
    KIPA2022 = "nnunet-kipa2022"
    TOPCOW2024 = "nnunet-topcow2024"
    PARSE2022 = "nnunet-parse2022"
    SPIDER = "nnunet-spider"
    MNMS = "nnunet-mnms"
    IMAGECAS = "nnunet-imagecas"
    ISLES2022 = "nnunet-isles2022"
    MAMA_MIA = "nnunet-mama-mia"
    LIDC_IDRI = "nnunet-lidc-idri"
    MSD_LUNG = "nnunet-msd-lung"
    ATM2022 = "nnunet-atm2022"
    AEROPATH = "nnunet-aeropath"
    RIBFRAC = "nnunet-ribfrac"
    CIRRMRI600 = "nnunet-cirrmri600"
    LLD_MMRI = "nnunet-lld-mmri"
    TRIALS2025_TASK3 = "nnunet-trials2025-task3"
    MRE_BOWEL = "nnunet-mre-bowel"
    MSD_COLON = "nnunet-msd-colon"
    NCI_ISBI2013 = "nnunet-nci-isbi2013"
    MSD_PROSTATE = "nnunet-msd-prostate"
    FEDBCA = "nnunet-fedbca"
    CC_TUMOR_HETEROGENEITY = "nnunet-cc-tumor-heterogeneity"
    ADRENAL_ACC_KI67 = "nnunet-adrenal-acc-ki67"
    BRAIN_METS_LUNG_MRI = "nnunet-brain-mets-lung-mri"
    BRATS2024_MEN_RT = "nnunet-brats2024-men-rt"
    BRATS2024_GLI = "nnunet-brats2024-gli"
    BRATS2024_MET = "nnunet-brats2024-met"
    WMH2017 = "nnunet-wmh2017"
    CROSSMODA2022_CET1 = "nnunet-crossmoda2022-cet1"
    TOM500 = "nnunet-tom500"
    TOOTHFAIRY2 = "nnunet-toothfairy2"
    PDDCA = "nnunet-pddca"
    EMIDEC = "nnunet-emidec"
    SOFT_TISSUE_SARCOMA = "nnunet-soft-tissue-sarcoma"
    MSD_HIPPOCAMPUS = "nnunet-msd-hippocampus"
    ACDC = "nnunet-acdc"
    AIIB2023 = "nnunet-aiib2023"
    AMOS2022 = "nnunet-amos2022"
    ATLAS2022_STROKE = "nnunet-atlas2022-stroke"
    ATRIASEG2018 = "nnunet-atriaseg2018"
    AUTOPET2023 = "nnunet-autopet2023"
    BRATS2024_AFRICA = "nnunet-brats2024-africa"
    BRATS2024_GOAT = "nnunet-brats2024-goat"
    BRATS2024_PED = "nnunet-brats2024-ped"
    BTCV = "nnunet-btcv"
    CARE2025_WHS = "nnunet-care2025-whs"
    CHAOS_MRI = "nnunet-chaos-mri"
    COVID_19_20 = "nnunet-covid-19-20"
    CTSPINE1K = "nnunet-ctspine1k"
    CURVAS = "nnunet-curvas"
    DUKE_LIVER = "nnunet-duke-liver"
    ENHANCE_PET_1_6K_CT = "nnunet-enhance-pet-1-6k-ct"
    FLARE2022 = "nnunet-flare2022"
    HANSEG_CT = "nnunet-hanseg-ct"
    KITS2019 = "nnunet-kits2019"
    KITS2021 = "nnunet-kits2021"
    MOUSE_TUMOR_CT = "nnunet-mouse-tumor-ct"
    MRBRAINS2018 = "nnunet-mrbrains2018"
    MSD_BRAINTUMOUR = "nnunet-msd-braintumour"
    MSD_HEART = "nnunet-msd-heart"
    MSD_SPLEEN = "nnunet-msd-spleen"
    NIH_PANCREAS_CT = "nnunet-nih-pancreas-ct"
    NSCLC_RADIOMICS = "nnunet-nsclc-radiomics"
    PROMISE12 = "nnunet-promise12"
    SEGTHOR = "nnunet-segthor"
    TOOTHFAIRY3 = "nnunet-toothfairy3"
    UPENN_GBM = "nnunet-upenn-gbm"
    VERSE2019 = "nnunet-verse2019"
    VERSE2020 = "nnunet-verse2020"
    WORD = "nnunet-word"
    SIAM = "siam"
    SIAM_V4 = "siam-v4"


def download_command(
    model_id: Annotated[DownloadModel, typer.Argument(help="Published MedMLX model ID.")],
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit stable JSON on stdout.")
    ] = False,
) -> None:
    """Download or reuse a named model bundle and print its model-folder path."""
    try:
        folder = weights_dir(
            model_id.value, progress=lambda message: typer.echo(message, err=True),
        )
    except (MissingDependencyError, OSError) as error:
        raise ContractError(str(error)) from error
    if json_output:
        typer.echo(json.dumps({
            "model_id": model_id.value,
            "weights_path": str(folder),
            "weights_revision": weights_revision(folder),
        }, sort_keys=True))
        return
    typer.echo(str(folder))
