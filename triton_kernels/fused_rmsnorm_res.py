import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_res_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    output_ptr,
    merged_ptr,
    width: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_WIDTH)
    mask = offsets < width

    x = tl.load(x_ptr + row * width + offsets, mask=mask, other=0).to(tl.float32)
    residual = tl.load(
        residual_ptr + row * width + offsets, mask=mask, other=0
    ).to(tl.float32)
    merged = (x + residual).to(output_ptr.dtype.element_ty).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0).to(tl.float32)

    mean_square = tl.sum(tl.where(mask, merged * merged, 0.0), axis=0) / width
    inverse_rms = tl.rsqrt(mean_square + eps)
    normalized = merged * inverse_rms * weight

    tl.store(output_ptr + row * width + offsets, normalized, mask=mask)
    tl.store(merged_ptr + row * width + offsets, merged, mask=mask)


def fused_rmsnorm_res(x, residual, weight, eps=1e-6):
    if not isinstance(x, torch.Tensor) or not isinstance(residual, torch.Tensor):
        raise TypeError("x and residual must be torch.Tensor instances")
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if x.ndim < 1:
        raise ValueError("x must have at least one dimension")
    if x.shape != residual.shape:
        raise ValueError("x and residual must have the same shape")
    if weight.ndim != 1 or weight.numel() != x.shape[-1]:
        raise ValueError("weight must be 1D and match the last dimension of x")
    if (
        x.device.type != "cuda"
        or residual.device != x.device
        or weight.device != x.device
    ):
        raise ValueError("x, residual, and weight must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("x must have dtype float16, bfloat16, or float32")
    if residual.dtype != x.dtype or weight.dtype != x.dtype:
        raise TypeError("x, residual, and weight must have the same dtype")
    if not x.is_contiguous() or not residual.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x, residual, and weight must be contiguous")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive value")

    width = x.shape[-1]
    if width == 0:
        raise ValueError("x must have a non-empty last dimension")
    rows = math.prod(x.shape[:-1])
    output = torch.empty_like(x)
    merged = torch.empty_like(x)
    if rows == 0:
        return output, merged

    _fused_rmsnorm_res_kernel[(rows,)](
        x,
        residual,
        weight,
        output,
        merged,
        width,
        eps,
        triton.next_power_of_2(width),
        num_warps=4,
    )
    return output, merged