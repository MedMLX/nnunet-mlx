"""Networks built from plans compared with the pinned upstream architecture."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import cast

import pytest
from nnunet_reference.arrays import host_array
from nnunet_reference.oracle.network import real_image_input

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec


@pytest.mark.oracle
@pytest.mark.metal
def test_forward_oracle_constructs_from_original_architecture_kwargs(
    tiny_model_plans: dict[str, object],
) -> None:
    """Construct the source forward oracle from original architecture keywords."""
    torch = pytest.importorskip("torch")
    upstream = pytest.importorskip("dynamic_network_architectures.architectures.unet")
    from importlib import import_module

    import numpy as np

    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.plans import PlansContract
    from nnunet_mlx.runtime import import_mlx
    from nnunet_mlx.storage.weights import convert_state_dict, load_converted_state

    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    architecture = cast(dict[str, object], plans.configuration.raw["architecture"])
    kwargs = dict(cast(dict[str, object], architecture["arch_kwargs"]))
    kwargs["n_stages"] = 2
    kwargs["nonlin_first"] = False
    kwargs["dropout_op"] = None
    kwargs["dropout_op_kwargs"] = None
    for key in ("conv_op", "norm_op", "nonlin"):
        module, name = cast(str, kwargs[key]).rsplit(".", 1)
        kwargs[key] = getattr(import_module(module), name)
    torch.manual_seed(31)
    source = upstream.PlainConvUNet(input_channels=1, num_classes=2, **kwargs).eval()
    spec = PlainConvUNetSpec.from_plans(
        plans.topology_payload(),
        configuration="3d_fullres",
        input_channels=1,
        num_classes=2,
    )
    candidate = PlainConvUNet(spec)
    load_converted_state(candidate, convert_state_dict(source.state_dict()))
    candidate.eval()
    values = real_image_input((8, 8, 8), 1)[None]
    with torch.no_grad():
        expected = source(torch.from_numpy(values)).numpy()
    mx, _ = import_mlx()
    actual = candidate(mx.array(values.transpose(0, 2, 3, 4, 1)))
    mx.eval(actual)
    np.testing.assert_allclose(
        host_array(actual).transpose(0, 4, 1, 2, 3),
        expected,
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.host
def test_plans_arch_kwargs_allowlist_covers_2d_3d_and_rejects_unknown_keys(
    tiny_model_plans: dict[str, object],
) -> None:
    """Enforce explicit PlainConvUNet and ResidualEncoderUNet arch_kwargs allowlists."""
    from nnunet_mlx.plans import PlansContract

    plans_3d = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    spec_3d = PlainConvUNetSpec.from_plans(
        plans_3d.topology_payload(), configuration="3d_fullres", input_channels=1, num_classes=2,
    )
    assert spec_3d.spatial_dims == 3

    plans_2d_payload = copy.deepcopy(plans_3d.topology_payload())
    configs = cast(dict[str, object], plans_2d_payload["configurations"])
    cfg_2d = cast(dict[str, object], configs["3d_fullres"])
    cfg_2d["patch_size"] = [8, 8]
    cfg_2d["spacing"] = [1.0, 1.0]
    arch_2d = cast(dict[str, object], cfg_2d["architecture"])
    kwargs_2d = cast(dict[str, object], arch_2d["arch_kwargs"])
    kwargs_2d["conv_op"] = "torch.nn.modules.conv.Conv2d"
    kwargs_2d["norm_op"] = "torch.nn.modules.instancenorm.InstanceNorm2d"
    kwargs_2d["kernel_sizes"] = [[3, 3], [3, 3]]
    kwargs_2d["strides"] = [[1, 1], [2, 2]]
    spec_2d = PlainConvUNetSpec.from_plans(
        plans_2d_payload, configuration="3d_fullres", input_channels=1, num_classes=2,
    )
    assert spec_2d.spatial_dims == 2

    def extract_arch(payload: dict[str, object]) -> dict[str, object]:
        cfgs = cast(dict[str, object], payload["configurations"])
        cfg = cast(dict[str, object], cfgs["3d_fullres"])
        return cast(dict[str, object], cfg["architecture"])

    bad_plain = copy.deepcopy(plans_3d.topology_payload())
    cast(dict[str, object], extract_arch(bad_plain)["arch_kwargs"])["stem_channels"] = 16
    with pytest.raises(ContractError, match="unsupported PlainConvUNet arch_kwargs"):
        PlainConvUNetSpec.from_plans(
            bad_plain, configuration="3d_fullres", input_channels=1, num_classes=2,
        )

    res_payload = copy.deepcopy(plans_3d.topology_payload())
    res_arch = extract_arch(res_payload)
    res_arch["network_class_name"] = (
        "dynamic_network_architectures.architectures.residual_unet.ResidualEncoderUNet"
    )
    res_kwargs = cast(dict[str, object], res_arch["arch_kwargs"])
    res_kwargs["n_blocks_per_stage"] = res_kwargs.pop("n_conv_per_stage")
    res_kwargs["stem_channels"] = 8
    res_kwargs["block"] = "dynamic_network_architectures.building_blocks.residual.BottleneckD"
    res_kwargs["bottleneck_channels"] = [2, 4]
    res_spec = ResidualEncoderUNetSpec.from_plans(
        res_payload, configuration="3d_fullres", input_channels=1, num_classes=2,
    )
    assert res_spec.effective_stem_channels == 8
    assert res_spec.bottleneck_channels == (2, 4)

    for key, value in (("nonlin_first", False), ("n_conv_per_stage", [2, 2]), ("typo_kwarg", 1)):
        bad_res = copy.deepcopy(res_payload)
        cast(dict[str, object], extract_arch(bad_res)["arch_kwargs"])[key] = value
        with pytest.raises(ContractError, match="unsupported ResidualEncoderUNet arch_kwargs"):
            ResidualEncoderUNetSpec.from_plans(
                bad_res, configuration="3d_fullres", input_channels=1, num_classes=2,
            )


@pytest.mark.host
def test_direct_spec_validates_positive_integers_and_rejects_booleans(
    tiny_spec: PlainConvUNetSpec,
    tiny_residual_spec: ResidualEncoderUNetSpec,
) -> None:
    """Reject zero, negative, and boolean topology entries even when bypassing from_plans."""
    bad_bool = cast(int, True)
    with pytest.raises(ContractError, match="input channels"):
        replace(tiny_spec, input_channels=bad_bool)
    with pytest.raises(ContractError, match="input channels"):
        replace(tiny_spec, num_classes=0)
    with pytest.raises(ContractError, match="features must be a positive integer"):
        replace(tiny_spec, features=(0, 8))
    with pytest.raises(ContractError, match="features must be a positive integer"):
        replace(tiny_spec, features=(bad_bool, 8))
    with pytest.raises(ContractError, match="encoder must be a positive integer"):
        replace(tiny_spec, encoder_convs=(0, 2))
    with pytest.raises(ContractError, match="decoder_convs must be a positive integer"):
        replace(tiny_spec, decoder_convs=(bad_bool,))
    with pytest.raises(ContractError, match="strides must be a positive integer"):
        replace(tiny_spec, strides=((1, 1, 1), (0, 2, 2)))
    with pytest.raises(ContractError, match="strides must be a positive integer"):
        replace(tiny_spec, strides=((1, 1, 1), (bad_bool, 2, 2)))
    with pytest.raises(ContractError, match="residual encoder must be a positive integer"):
        replace(tiny_residual_spec, encoder_blocks=(1, 0, 4))
    with pytest.raises(ContractError, match="stem channels must be a positive integer"):
        replace(tiny_residual_spec, stem_channels=bad_bool)
    with pytest.raises(ContractError, match="bottleneck channels must be a positive integer"):
        replace(tiny_residual_spec, bottleneck_channels=(2, bad_bool, 8))
