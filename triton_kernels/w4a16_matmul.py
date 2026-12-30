from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class W4A16Weight:
    packed: torch.Tensor
    scales: torch.Tensor
    k: int
    n: int
    group_size: int


@triton.jit
def _w4a16_matmul_kernel(
    a_ptr,
    packed_ptr,
    scales_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(tl.cdiv(K, BLOCK_K)):
        tile_k = k_start * BLOCK_K + ks
        a = tl.load(
            a_ptr + rows[:, None] * K + tile_k[None, :],
            mask=(rows[:, None] < M) & (tile_k[None, :] < K),
            other=0,
        )

        packed_offset = (tile_k[:, None] // 2) * N + cols[None, :]
        packed = tl.load(
            packed_ptr + packed_offset,
            mask=(tile_k[:, None] < K) & (cols[None, :] < N),
            other=0,
        ).to(tl.int32)
        nibble = (packed >> ((tile_k[:, None] & 1) * 4)) & 0xF
        signed = tl.where(nibble >= 8, nibble - 16, nibble)

        group = tile_k // GROUP_SIZE
        scale = tl.load(
            scales_ptr + group[:, None] * N + cols[None, :],
            mask=(tile_k[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        b = (signed.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
        accumulator += tl.dot(a, b)

    output = accumulator.to(tl.float16)
    tl.store(
        out_ptr + rows[:, None] * N + cols[None, :],
        output,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def quantize_w4a16(weight, group_size=128):
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError("weight must have shape [K, N]")
    if weight.shape[0] == 0 or weight.shape[1] == 0:
        raise ValueError("weight dimensions must be non-empty")
    if not weight.is_floating_point():
        raise TypeError("weight must have a floating-point dtype")
    if not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if not torch.isfinite(weight).all().item():
        raise ValueError("weight must contain only finite values")

    k, n = weight.shape
    group_count = triton.cdiv(k, group_size)
    padded_k = group_count * group_size
    padded = torch.zeros(
        (padded_k, n), dtype=torch.float32, device=weight.device
    )
    padded[:k] = weight.to(torch.float32)
    groups = padded.view(group_count, group_size, n)
    max_abs = groups.abs().amax(dim=1)
    scales = (max_abs / 7.0).to(torch.float16)
    min_scale = torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps
    scales = torch.where(max_abs == 0, 0, scales.clamp_min(min_scale))
    effective_scales = scales.to(torch.float32)
    safe_scales = torch.where(effective_scales == 0, 1, effective_scales)
    quantized = torch.round(groups / safe_scales[:, None, :])
    quantized = quantized.clamp(-8, 7).to(torch.int8).reshape(padded_k, n)[:k]

    even_count = triton.cdiv(k, 2)
    even = torch.zeros((even_count, n), dtype=torch.int16, device=weight.device)
    odd = torch.zeros_like(even)
    even[: (k + 1) // 2] = quantized[0::2].to(torch.int16)
    if k > 1:
        odd[: k // 2] = quantized[1::2].to(torch.int16)
    packed = ((odd & 0xF) << 4) | (even & 0xF)
    return W4A16Weight(
        packed.to(torch.uint8).contiguous(),
        scales.contiguous(),
        k,
        n,
        group_size,
    )


def dequantize_w4a16(weight):
    if not isinstance(weight, W4A16Weight):
        raise TypeError("weight must be a W4A16Weight")
    indices = torch.arange(weight.k, device=weight.packed.device)
    packed = weight.packed[indices // 2].to(torch.int16)
    nibble = (packed >> ((indices % 2)[:, None] * 4)) & 0xF
    signed = torch.where(nibble >= 8, nibble - 16, nibble).to(torch.float32)
    scales = weight.scales[indices // weight.group_size].to(torch.float32)
    return (signed * scales).to(torch.float16)


def w4a16_matmul(activations, weight):
    if not isinstance(activations, torch.Tensor):
        raise TypeError("activations must be a torch.Tensor")
    if not isinstance(weight, W4A16Weight):
        raise TypeError("weight must be a W4A16Weight")
    if activations.ndim != 2:
        raise ValueError("activations must have shape [M, K]")
    if activations.dtype != torch.float16:
        raise TypeError("activations must have dtype float16")
    if activations.shape[1] != weight.k:
        raise ValueError("activation K dimension must match the quantized weight")
    if weight.k <= 0 or weight.n <= 0 or weight.group_size <= 0:
        raise ValueError("weight dimensions and group_size must be positive")
    if activations.device.type != "cuda" or weight.packed.device != activations.device:
        raise ValueError("activations and weight must be on the same CUDA device")
    if weight.scales.device != activations.device:
        raise ValueError("activations and scales must be on the same CUDA device")
    if not activations.is_contiguous():
        raise ValueError("activations must be contiguous")
    if (
        weight.packed.dtype != torch.uint8
        or weight.packed.shape != (triton.cdiv(weight.k, 2), weight.n)
        or not weight.packed.is_contiguous()
        or weight.scales.dtype != torch.float16
        or weight.scales.shape != (triton.cdiv(weight.k, weight.group_size), weight.n)
        or not weight.scales.is_contiguous()
    ):
        raise ValueError("weight has an invalid packed or scale layout")

    m = activations.shape[0]
    output = torch.empty((m, weight.n), device=activations.device, dtype=torch.float16)
    if m == 0:
        return output
    block_m, block_n, block_k = 32, 64, 32
    _w4a16_matmul_kernel[(triton.cdiv(m, block_m), triton.cdiv(weight.n, block_n))](
        activations,
        weight.packed,
        weight.scales,
        output,
        m,
        weight.n,
        weight.k,
        weight.group_size,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=3,
    )
    return output