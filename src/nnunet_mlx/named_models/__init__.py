"""Released nnU-Net models with fixed configurations.

``dkfz`` holds one table entry per declaration-only model. A model with its own
logic has a module that declares it as ``MODEL``. Each model's ``run`` returns
the label map as ``outputs["mask"]`` on the input grid. Importing a module does
not initialize MLX.
"""

from dataclasses import dataclass

READINESS = "nnunet_mlx.medmlx:readiness"


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointSource:
    """Source details for a named checkpoint outside the DKFZ Model Hub.

    The pinned weight repository supplies the URL unless the original research
    source differs from the download location.
    """

    id: str
    label: str
    dataset: str
    input_channels: tuple[str, ...]
    asset_hint: str
    source_url: str | None = None
