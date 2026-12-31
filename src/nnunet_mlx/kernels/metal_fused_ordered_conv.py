"""Register-blocked FP32 convolution for the source-order profiles.

Derived from the Apache-2.0 metal_ordered_conv.py implementation at a01d237.
Each output retains bias-first accumulation in eight-product fragments, with
one or eight input channels per block. Halos read as positive zero and logical
network axes remain NDHWC.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel
    from mlx.core import array


_PACK_SOURCE = r"""
uint tid = thread_position_in_threadgroup.x;
if (C == 1) {
    // A single channel needs no transpose tile; one thread per padded voxel.
    uint p = thread_position_in_grid.x;
    uint b = threadgroup_position_in_grid.z;
    if (p >= DP * HP * WP) return;
    int z = int(p / (HP * WP)) - PD;
    int y = int((p / WP) % HP) - PH;
    int x = int(p % WP) - PW;
    float value = 0;
    if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W)
        value = values[b*values_strides[0]+z*values_strides[1]+y*values_strides[2]
                       +x*values_strides[3]];
    packed[b * (DP * HP * WP) + p] = value;
    return;
}
uint p0 = threadgroup_position_in_grid.x * 32;
uint c0 = threadgroup_position_in_grid.y * 32;
uint b = threadgroup_position_in_grid.z;
threadgroup float tile[32 * 33];
if (values_strides[4] != 1) {
    // Fused normalization already emits dense channels-first storage.
    for (uint i = tid; i < 1024; i += 256) {
        uint c = c0 + i / 32, p = p0 + i % 32;
        int z = int(p / (HP * WP)) - PD;
        int y = int((p / WP) % HP) - PH;
        int x = int(p % WP) - PW;
        float value = 0;
        if (p < DP * HP * WP && c < C && z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W)
            value = values[b*values_strides[0]+z*values_strides[1]+y*values_strides[2]
                           +x*values_strides[3]+c*values_strides[4]];
        if (c < C && p < DP * HP * WP)
            packed[(b * C + c) * (DP * HP * WP) + p] = value;
    }
} else {
    for (uint i = tid; i < 1024; i += 256) {
        uint p = p0 + i / 32, c = c0 + i % 32;
        int z = int(p / (HP * WP)) - PD;
        int y = int((p / WP) % HP) - PH;
        int x = int(p % WP) - PW;
        float value = 0;
        if (p < DP * HP * WP && c < C && z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W)
            value = values[b*values_strides[0]+z*values_strides[1]+y*values_strides[2]
                           +x*values_strides[3]+c*values_strides[4]];
        tile[(i / 32) * 33 + i % 32] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024; i += 256) {
        uint c = c0 + i / 32, p = p0 + i % 32;
        if (c < C && p < DP * HP * WP)
            packed[(b * C + c) * (DP * HP * WP) + p] = tile[(i % 32) * 33 + i / 32];
    }
}
"""


_CONV_HEADER = r"""
#include <metal_simdgroup_matrix>
"""


# Rows are output positions (b, z, y, x; x fastest) and columns are output
# channels. Each simdgroup owns TM x TN 8x8 fragments and gathers its own A
# operands straight from the packed NCDHW input: row r and reduction index
# k address values[rowbase(r) + offset(k)] without staging the input windows.
# Fragments stay in float2
# registers (simdgroup_matrix arrays spill) using MLX's 8x8 lane layout.
# Every output keeps the original arithmetic: bias + 0 first, then one
# simdgroup MMA per K8 chunk in ascending k, with the same zero-padded chunk
# count as the earlier K32-staged kernel.
_CONV_SOURCE = r"""
constexpr int KT = KD * KH * KW;
constexpr int K = C * KT;
constexpr uint CS = uint(DP) * HP * WP;
constexpr int ROWS = B * OD * OH * OW;
constexpr int CHUNKS = ((K + 31) / 32) * 4;
constexpr int FULL_CHUNKS = K / 8;
constexpr bool CACHE_OFFSETS = KT <= 64;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint qid = lane / 4;
uint fm = (qid & 4) + ((lane / 2) % 4);
uint fn = (qid & 2) * 2 + (lane % 2) * 2;
uint row0 = (threadgroup_position_in_grid.y * WM + sg % WM) * (TM * 8);
uint col0 = (threadgroup_position_in_grid.z * WN + sg / WM) * (TN * 8);
uint rowbase[TM];
bool rowok[TM];
int3 origins[TM];
bool interior[TM];
uint valid_taps[TM];
#pragma unroll
for (int i = 0; i < TM; ++i) {
    uint row = row0 + i * 8 + fm;
    rowok[i] = row < ROWS;
    // Tail rows read a valid position; rows never mix in an MMA and are not stored.
    row = rowok[i] ? row : 0;
    int x = int(row % OW) * SW - PW;
    int y = int((row / OW) % OH) * SH - PH;
    int z = int((row / (OW * OH)) % OD) * SD - PD;
    uint b = row / (OW * OH * OD);
    rowbase[i] = ((b * C * DP + uint(z)) * HP + uint(y)) * WP + uint(x);
    // Each channel block visits the same spatial taps. For footprints
    // that fit in one uint, check the image bounds only once per row.
    if constexpr (VIRTUAL_PADDING && KT <= 32) {
        uint mask = 0;
        #pragma unroll
        for (uint t = 0; t < KT; ++t) {
            int3 p = int3(x, y, z) + int3(t % KW, (t / KW) % KH, t / (KW * KH));
            if (uint(p.x) < WP && uint(p.y) < HP && uint(p.z) < DP)
                mask |= 1u << t;
        }
        valid_taps[i] = mask;
    } else if constexpr (VIRTUAL_PADDING) {
        origins[i] = int3(x, y, z);
        interior[i] = x >= 0 && y >= 0 && z >= 0
            && x + KW <= WP && y + KH <= HP && z + KD <= DP;
    }
}
float2 acc[TM][TN];
#pragma unroll
for (int j = 0; j < TN; ++j) {
    uint oc = col0 + j * 8 + fn;
    float2 init = float2(
        (FULL_OUTPUT || oc < O) ? bias[oc] + 0.0f : 0.0f,
        (FULL_OUTPUT || oc + 1 < O) ? bias[oc + 1] + 0.0f : 0.0f);
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i][j] = init;
}
auto tap_offset = [](uint tap) -> uint {
    return (tap / (KH * KW)) * (HP * WP) + ((tap / KW) % KH) * WP + tap % KW;
};
auto offset_of = [&](uint k) -> uint {
    uint channel = (k / (CB * KT)) * CB + k % CB;
    return channel * CS + tap_offset((k / CB) % KT);
};
auto sample = [&](uint row, uint offset, uint k) -> float {
    if constexpr (VIRTUAL_PADDING && KT <= 32) {
        uint tap = (k / CB) % KT;
        if (!(valid_taps[row] & (1u << tap))) return 0.0f;
    } else if constexpr (VIRTUAL_PADDING) {
        if (!interior[row]) {
            uint tap = (k / CB) % KT;
            int3 texel = origins[row] + int3(tap % KW, (tap / KW) % KH, tap / (KH * KW));
            if (uint(texel.x) >= WP || uint(texel.y) >= HP || uint(texel.z) >= DP) return 0.0f;
        }
    }
    return values[rowbase[row] + offset];
};
// Each eight-product fragment advances 8/CB taps without changing the channel
// within its block when CB divides 8. The small table covers all taps with at least 64 threads.
// Keep both tables aligned under Metal shader validation. Odd lengths can
// otherwise corrupt the tap offsets, as in medmlx-core's precision kernel.
constexpr int TABLE_SIZE = CACHE_OFFSETS ? (KT + 15) / 16 * 16 : 16;
threadgroup uint delta_table[TABLE_SIZE];
threadgroup ushort next_table[TABLE_SIZE];
if constexpr (CACHE_OFFSETS) {
    uint t = thread_position_in_threadgroup.x;
    constexpr uint TAPS_PER_CHUNK = 8 / CB;
    if (t < uint(KT)) {
        uint next = (t + TAPS_PER_CHUNK) % KT;
        delta_table[t] = ((t + TAPS_PER_CHUNK) / KT) * CB * CS + tap_offset(next) - tap_offset(t);
        next_table[t] = ushort(next);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint offset0 = offset_of(fn), offset1 = offset_of(fn + 1);
uint tap0 = (fn / CB) % KT, tap1 = ((fn + 1) / CB) % KT;
for (int chunk = 0; chunk < CHUNKS; ++chunk) {
    int k0 = chunk * 8;
    float2 a[TM], w[TN];
    if (chunk < FULL_CHUNKS) {
        uint o0, o1;
        if constexpr (CACHE_OFFSETS) {
            o0 = offset0;
            o1 = offset1;
            offset0 += delta_table[tap0];
            offset1 += delta_table[tap1];
            tap0 = next_table[tap0];
            tap1 = next_table[tap1];
        } else {
            o0 = offset_of(k0 + fn);
            o1 = offset_of(k0 + fn + 1);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            a[i] = float2(sample(i, o0, k0 + fn), sample(i, o1, k0 + fn + 1));
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            uint oc = col0 + j * 8 + fn;
            w[j] = float2(
                (FULL_OUTPUT || oc < O) ? weights[(k0 + fm) * O + oc] : 0.0f,
                (FULL_OUTPUT || oc + 1 < O) ? weights[(k0 + fm) * O + oc + 1] : 0.0f);
        }
    } else {
        // K tail: both operands are exact zeros past K, as in the staged kernel.
        int ka = k0 + fn, kb = ka + 1, kw = k0 + fm;
        uint o0 = offset_of(min(ka, K - 1)), o1 = offset_of(min(kb, K - 1));
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            a[i] = float2(ka < K ? sample(i, o0, ka) : 0.0f,
                          kb < K ? sample(i, o1, kb) : 0.0f);
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            uint oc = col0 + j * 8 + fn;
            w[j] = float2(
                (kw < K && (FULL_OUTPUT || oc < O)) ? weights[kw * O + oc] : 0.0f,
                (kw < K && (FULL_OUTPUT || oc + 1 < O)) ? weights[kw * O + oc + 1] : 0.0f);
        }
    }
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            metal::simdgroup_float8x8 am, wm, cm;
            am.thread_elements()[0] = a[i].x;
            am.thread_elements()[1] = a[i].y;
            wm.thread_elements()[0] = w[j].x;
            wm.thread_elements()[1] = w[j].y;
            cm.thread_elements()[0] = acc[i][j].x;
            cm.thread_elements()[1] = acc[i][j].y;
            simdgroup_multiply_accumulate(cm, am, wm, cm);
            acc[i][j] = float2(cm.thread_elements()[0], cm.thread_elements()[1]);
        }
    }
}
"""

_STORE = r"""
#pragma unroll
for (int i = 0; i < TM; ++i) {
    uint row = row0 + i * 8 + fm;
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        uint oc = col0 + j * 8 + fn;
        if (rowok[i] && (FULL_OUTPUT || oc < O)) result[row * O + oc] = acc[i][j].x;
        if (rowok[i] && (FULL_OUTPUT || oc + 1 < O)) result[row * O + oc + 1] = acc[i][j].y;
    }
}
"""

# Match _add_weighted_tile: round the FP32 product before adding the old
# half-precision sum. Contracting these operations changes some final scores.
_WEIGHTED_STORE = r"""
{
#pragma clang fp contract(off)
#pragma unroll
for (int i = 0; i < TM; ++i) {
    if (!rowok[i]) continue;
    uint row = row0 + i * 8 + fm;
    uint x = row % OW, y = (row / OW) % OH, z = row / (OW * OH);
    uint plane = (z + origin[0]) % OD;
    ulong voxel = (ulong(plane) * window_shape[1] + y + origin[1]) * window_shape[2]
                  + x + origin[2];
    float importance = gaussian[row];
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        uint oc = col0 + j * 8 + fn;
        if (oc >= O) continue;
        ulong index = voxel * O + oc;
        float2 previous = float2(window[index], window[index + 1]);
        float2 updated = previous + acc[i][j] * importance;
        result[row * O + oc] = half(updated.x);
        result[row * O + oc + 1] = half(updated.y);
    }
}
}
"""


# One thread per padded NCDHW element, x fastest. Channels below CU come from
# the stride-matched transpose matmul rows (low-resolution voxel, CU x KT
# columns ordered channel then kernel tap) plus their bias in one float32 add,
# exactly like the separate reshape/transpose/bias path; the remaining channels
# copy the strided NDHWC skip. Halo positions stay positive zero.
_UPSAMPLE_CONCAT_PACK_SOURCE = r"""
uint p = thread_position_in_grid.x;
uint c = thread_position_in_grid.y;
uint b = thread_position_in_grid.z;
if (p >= DP * HP * WP) return;
int z = int(p / (HP * WP)) - PD;
int y = int((p / WP) % HP) - PH;
int x = int(p % WP) - PW;
float value = 0.0f;
if (z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W) {
    if (c < CU) {
        uint row = ((b * (D / KD) + uint(z) / KD) * (H / KH) + uint(y) / KH) * (W / KW)
            + uint(x) / KW;
        uint tap = ((uint(z) % KD) * KH + uint(y) % KH) * KW + uint(x) % KW;
        value = projected[row * projected_strides[0]
                          + (c * (KD * KH * KW) + tap) * projected_strides[1]] + bias[c];
    } else {
        value = skip[b * skip_strides[0] + z * skip_strides[1] + y * skip_strides[2]
                     + x * skip_strides[3] + (c - CU) * skip_strides[4]];
    }
}
packed[((b * (CU + CS) + c) * DP * HP + (p / WP)) * WP + p % WP] = value;
"""


@lru_cache(maxsize=1)
def _upsample_concat_pack_kernel() -> MetalKernel:
    """Build the fused upsample, skip concatenation and packing kernel."""
    import mlx.core as mx

    return cast(
        "MetalKernel",
        mx.fast.metal_kernel(
            name="totalseg_upsample_concat_pack", input_names=["projected", "bias", "skip"],
            output_names=["packed"], source=_UPSAMPLE_CONCAT_PACK_SOURCE,
            ensure_row_contiguous=False, compile_options={"math_mode": "safe"},
        ),
    )


def upsample_concat_padded(
    projected: array, bias: array, skip: array, kernel: tuple[int, int, int],
    padding: tuple[int, int, int],
) -> array:
    """Pack ``concat(transpose_conv + bias, skip)`` with a positive-zero halo.

    ``projected`` is the ``(B*D/KD*H/KH*W/KW, CU*KD*KH*KW)`` matmul output of a
    stride-equals-kernel transpose convolution before its spatial shuffle and
    bias; ``skip`` is logical NDHWC at the upsampled resolution. Returns dense
    ``(B, CU + CS, D + 2PD, H + 2PH, W + 2PW)`` storage for the next convolution.
    Callers must supply float32 tensors, positive kernel dimensions and matching
    channel shapes; these preconditions are not fully checked here.
    """
    import mlx.core as mx

    from nnunet_mlx.errors import ContractError

    batch, depth, height, width, skip_channels = skip.shape
    kd, kh, kw = kernel
    pd, ph, pw = padding
    upsampled = bias.shape[0]
    if (
        min(padding) < 0
        or depth % kd or height % kh or width % kw
        or projected.shape != (batch * depth * height * width // (kd * kh * kw),
                               upsampled * kd * kh * kw)
    ):
        raise ContractError("fused upsampling requires matching transpose and skip shapes")
    dp, hp, wp = depth + 2 * pd, height + 2 * ph, width + 2 * pw
    return _upsample_concat_pack_kernel()(
        inputs=[projected, bias, skip],
        template=list(dict(
            CU=upsampled, CS=skip_channels, D=depth, H=height, W=width,
            KD=kd, KH=kh, KW=kw, DP=dp, HP=hp, WP=wp, PD=pd, PH=ph, PW=pw,
        ).items()),
        grid=(dp * hp * wp, upsampled + skip_channels, batch), threadgroup=(256, 1, 1),
        output_shapes=[(batch, upsampled + skip_channels, dp, hp, wp)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=1)
def _pack_kernel() -> MetalKernel:
    """Build the padded input packing kernel for ordered convolution."""
    import mlx.core as mx

    return cast(
        "MetalKernel",
        mx.fast.metal_kernel(
            name="totalseg_ordered_pack_pad", input_names=["values"], output_names=["packed"],
            source=_PACK_SOURCE, ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        ),
    )


@lru_cache(maxsize=2)
def _conv_kernel(weighted: bool) -> MetalKernel:
    """Share the ordered accumulation loop between both output formats."""
    import mlx.core as mx

    inputs = ["values", "weights", "bias"]
    if weighted:
        inputs.extend(("window", "gaussian", "origin"))
    return cast(
        "MetalKernel",
        mx.fast.metal_kernel(
            name="totalseg_weighted_head" if weighted else "totalseg_padded_ordered_conv3d",
            input_names=inputs, output_names=["result"], header=_CONV_HEADER,
            source=_CONV_SOURCE + (_WEIGHTED_STORE if weighted else _STORE),
            compile_options={"math_mode": "safe"},
        ),
    )


def padded_ordered_conv3d(
    values: array, weight: array, bias: array, stride: tuple[int, ...], padding: tuple[int, ...],
) -> array:
    """Pack strided float32 NDHWC input and its halo before ordered convolution.

    ``weight`` is ``(O, KD, KH, KW, C)`` and ``bias`` has ``O`` entries;
    ``stride`` and nonnegative symmetric ``padding`` follow the spatial axes.
    The result is float32 NDHWC. Callers must provide compatible weight and
    bias shapes and positive strides; these are not fully checked here.
    """
    import mlx.core as mx

    from nnunet_mlx.errors import ContractError

    batch, depth, height, width, channels = values.shape
    pd, ph, pw = padding
    if min(padding) < 0:
        raise ContractError("padded convolution requires nonnegative padding")
    dp, hp, wp = depth + 2 * pd, height + 2 * ph, width + 2 * pw
    if any(padding):
        packed_values = _pack_kernel()(
            inputs=[values],
            template=list(dict(
                B=batch, C=channels, D=depth, H=height, W=width,
                DP=dp, HP=hp, WP=wp, PD=pd, PH=ph, PW=pw,
            ).items()),
            grid=(
                dp * hp * wp if channels == 1 else 256 * ((dp * hp * wp + 31) // 32),
                (channels + 31) // 32, batch,
            ),
            threadgroup=(256, 1, 1), output_shapes=[(batch, channels, dp, hp, wp)],
            output_dtypes=[mx.float32],
        )[0]
    else:
        packed_values = mx.transpose(values, (0, 4, 1, 2, 3))
    return ordered_conv3d_from_packed(packed_values, weight, bias, stride)


def ordered_conv3d(
    values: array, weight: array, bias: array, stride: tuple[int, ...], padding: tuple[int, ...],
    *, channel_block: int = 1,
) -> array:
    """Convolve NDHWC data with a virtual halo in the source channel-block order."""
    import mlx.core as mx

    return _ordered_convolution(
        mx.transpose(values, (0, 4, 1, 2, 3)), weight, bias, stride, padding, channel_block,
    )


def ordered_conv3d_from_packed(
    packed_values: array, weight: array, bias: array, stride: tuple[int, ...],
) -> array:
    """Convolve dense NCDHW values whose positive-zero halo is already applied.

    ``weight`` is ``(O, KD, KH, KW, C)`` and ``bias`` has ``O`` entries; output
    is float32 NDHWC. Compatible arrays and positive strides are caller
    preconditions. A nonpositive output extent or fewer than two output positions
    raises ``ContractError``.
    """
    return _ordered_convolution(packed_values, weight, bias, stride, (0, 0, 0), 1)


def _ordered_convolution(
    values: array, weight: array, bias: array, stride: tuple[int, ...],
    padding: tuple[int, ...], channel_block: int,
    *, blend: tuple[array, array, array] | None = None,
) -> array:
    """Pack weights and dispatch the kernel with stored or virtual padding."""
    import mlx.core as mx

    from nnunet_mlx.errors import ContractError

    batch, channels, dp, hp, wp = values.shape
    block = 1 if channels == 1 else channel_block
    if channel_block not in (1, 8) or channels % block:
        raise ContractError("ordered convolution requires complete channel blocks of 1 or 8")
    outputs, kd, kh, kw, _ = weight.shape
    sd, sh, sw = stride
    pd, ph, pw = padding
    od, oh, ow = (
        (dp + 2 * pd - kd) // sd + 1,
        (hp + 2 * ph - kh) // sh + 1,
        (wp + 2 * pw - kw) // sw + 1,
    )
    if min(od, oh, ow) < 1 or batch * min(4, od) * oh * ow < 2:
        raise ContractError("ordered convolution requires at least two output positions")
    positions = batch * od * oh * ow
    # 4x4 fragments per simdgroup fit in registers; tiny bottleneck maps use
    # 2x4 so enough threadgroups stay resident.
    row_fragments = 4 if positions > 512 else 2
    column_fragments = min(4, (outputs + 7) // 8)
    simdgroups = 4 if positions > 512 else 2
    # For the weighted head, neighboring SIMD groups read and write adjacent
    # classes of the same voxels. Each group still reduces K in the same order.
    wm, wn = (1, simdgroups) if blend is not None else (simdgroups, 1)
    block_rows, block_columns = wm * row_fragments * 8, wn * column_fragments * 8
    dimensions = dict(
        FULL_OUTPUT=outputs % block_columns == 0,
        TM=row_fragments, TN=column_fragments, WM=wm, WN=wn,
        B=batch, DP=dp, HP=hp, WP=wp, C=channels, O=outputs, CB=block,
        VIRTUAL_PADDING=any(padding), PD=pd, PH=ph, PW=pw,
        KD=kd, KH=kh, KW=kw, SD=sd, SH=sh, SW=sw, OD=od, OH=oh, OW=ow,
    )
    grouped = mx.reshape(weight, (outputs, kd, kh, kw, channels // block, block))
    packed_weights = mx.reshape(mx.transpose(grouped, (4, 1, 2, 3, 5, 0)), (-1, outputs))
    inputs = [values, packed_weights, bias]
    if blend is not None:
        inputs.extend(blend)
    return _conv_kernel(blend is not None)(
        inputs=inputs, template=list(dimensions.items()),
        grid=(
            32 * simdgroups,
            (positions + block_rows - 1) // block_rows,
            (outputs + block_columns - 1) // block_columns,
        ),
        threadgroup=(32 * simdgroups, 1, 1), output_shapes=[(batch, od, oh, ow, outputs)],
        output_dtypes=[mx.float32 if blend is None else mx.float16],
    )[0]


def weighted_ordered_head(
    features: array, weight: array, bias: array, window: array, gaussian: array,
    origin: tuple[int, int, int],
) -> array:
    """Project one NDHWC tile into an FP16 ring update without storing FP32 logits.

    The first origin coordinate is the physical plane in the ring. Only depth
    wraps. Each lane writes two adjacent classes, so the head width must be even.
    """
    import mlx.core as mx

    from nnunet_mlx.errors import ContractError

    classes = weight.shape[0]
    if (
        features.ndim != 5 or features.shape[0] != 1 or features.dtype != mx.float32
        or weight.shape != (classes, 1, 1, 1, features.shape[-1]) or classes % 2
        or bias.shape != (classes,) or weight.dtype != mx.float32 or bias.dtype != mx.float32
        or gaussian.shape != (*features.shape[1:4], 1) or gaussian.dtype != mx.float16
        or window.ndim != 4 or window.dtype != mx.float16 or window.shape[-1] != classes
        or window.shape[0] != features.shape[1] or not 0 <= origin[0] < window.shape[0]
        or not 0 <= origin[1] <= window.shape[1] - features.shape[2]
        or not 0 <= origin[2] <= window.shape[2] - features.shape[3]
    ):
        raise ContractError("ordered segmentation head and FP16 window geometry do not match")
    return _ordered_convolution(
        mx.transpose(features, (0, 4, 1, 2, 3)), weight, bias, (1, 1, 1), (0, 0, 0), 1,
        blend=(window, gaussian, mx.array(origin, dtype=mx.uint32)),
    )
