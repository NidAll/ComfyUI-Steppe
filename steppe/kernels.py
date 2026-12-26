"""
Fused CUDA kernels of the image networks (window transformer blocks, AyVAE residual blocks).

The eager networks spend about half of their time moving activations: window partition / merge copies, one mask per
window and head, separate normalization, modulation and activation passes. The Triton kernels below read the plain
[H, W, C] activations once and write the result once. The math is the eager math, accumulated in float32.

float16 activations also use the float16-accumulating matrix multiply and convolution of comfy-kitchen, which run at
twice the rate of the float32-accumulating ones on consumer GPUs. bfloat16 activations keep float32 accumulation.

`available` decides per call; the callers keep the eager path for CPU, other vendors, missing Triton
and an older comfy-kitchen.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

try:
    import triton
    import triton.language as tl
except Exception:  # not installed or unusable on this platform
    triton = None
try:
    import comfy_kitchen

    comfy_kitchen.adaln, comfy_kitchen.fp16_linear, comfy_kitchen.fp16_conv3d
except Exception:  # outside ComfyUI, or a version without these operations
    comfy_kitchen = None

WINDOW = 8
WINDOW_TOKENS = WINDOW * WINDOW
HALF_DTYPES = (torch.bfloat16, torch.float16)


def available(values: torch.Tensor) -> bool:
    return (
        triton is not None
        and comfy_kitchen is not None
        and torch.version.cuda is not None
        and values.is_cuda
        and values.dtype in HALF_DTYPES
        and not values.requires_grad
    )


def fast_float16(device: torch.device) -> bool:
    """
    Whether float16 networks run the fused kernels with float16 accumulation, which is opt-in (ComfyUI:
    --fast fp16_accumulation).
    """
    return (
        triton is not None
        and comfy_kitchen is not None
        and torch.version.cuda is not None
        and device.type == "cuda"
        and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
    )


if triton is not None:

    @triton.jit
    def _window_attention_kernel(
        qkv_ptr, query_weight_ptr, key_weight_ptr, bias_ptr, out_ptr,
        height, width, dim, row_offset, column_offset, window_columns,
        HEAD_DIM: tl.constexpr, DTYPE: tl.constexpr,
    ):
        """One window and head per program: QK RMS norm, scores + relative bias, softmax, values."""
        window, head = tl.program_id(0), tl.program_id(1)
        token = tl.arange(0, 64)
        channel = tl.arange(0, HEAD_DIM)
        y = (window // window_columns) * 8 - row_offset + token // 8
        x = (window % window_columns) * 8 - column_offset + token % 8
        inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        position = y * width + x
        source = position[:, None] * (3 * dim) + head * HEAD_DIM + channel[None, :]
        q = tl.load(qkv_ptr + source, mask=inside[:, None], other=0.0).to(tl.float32)
        k = tl.load(qkv_ptr + source + dim, mask=inside[:, None], other=0.0).to(tl.float32)
        v = tl.load(qkv_ptr + source + 2 * dim, mask=inside[:, None], other=0.0)
        q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / HEAD_DIM + 1e-6)
        k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / HEAD_DIM + 1e-6)
        q = q * q_scale[:, None] * tl.load(query_weight_ptr + channel).to(tl.float32)[None, :]
        k = k * k_scale[:, None] * tl.load(key_weight_ptr + channel).to(tl.float32)[None, :]
        scores = tl.dot(q.to(DTYPE), tl.trans(k.to(DTYPE))) * (HEAD_DIM ** -0.5)
        scores += tl.load(bias_ptr + head * 4096 + token[:, None] * 64 + token[None, :]).to(tl.float32)
        # tokens outside the image are the other side of a cyclically shifted window: never attended
        scores = tl.where(inside[None, :], scores, float("-inf"))
        weights = tl.exp(scores - tl.max(scores, axis=1)[:, None])
        weights = weights / tl.sum(weights, axis=1)[:, None]
        attended = tl.dot(weights.to(DTYPE), v)
        target = position[:, None] * dim + head * HEAD_DIM + channel[None, :]
        tl.store(out_ptr + target, attended.to(DTYPE), mask=inside[:, None])

    @triton.jit
    def _depthwise_gelu_kernel(
        carry_ptr, x_ptr, weight_ptr, bias_ptr, out_ptr,
        carry_rows, input_rows, rows, width, channels, top,
        DTYPE: tl.constexpr, ROWS: tl.constexpr, BLOCK_X: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        """
        GELU (tanh) of a zero padded depthwise 3x3 convolution, channels last. Every program slides down ROWS output
        rows and adds each input row to the three outputs it belongs to, so it is read once.
        """
        first = tl.program_id(0) * ROWS
        x = tl.program_id(1) * BLOCK_X + tl.arange(0, BLOCK_X)
        channel = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = channel < channels
        bias = tl.load(bias_ptr + channel, mask=valid, other=0.0).to(tl.float32)[None, :]
        at = x[:, None] * channels + channel[None, :]
        middle = valid[None, :] & (x < width)[:, None]
        left = middle & (x > 0)[:, None]
        right = valid[None, :] & (x + 1 < width)[:, None]
        kernel = weight_ptr + channel * 9
        above = tl.zeros((BLOCK_X, BLOCK_C), dtype=tl.float32)
        current = tl.zeros((BLOCK_X, BLOCK_C), dtype=tl.float32)
        for step in range(ROWS + 2):
            source = first + top + step - 1
            if source < carry_rows:
                row_ptr = carry_ptr + source * width * channels
            else:
                row_ptr = x_ptr + (source - carry_rows) * width * channels
            exists = (source >= 0) & (source < carry_rows + input_rows)
            pixels_left = tl.load(row_ptr + at - channels, mask=left & exists, other=0.0).to(tl.float32)
            pixels = tl.load(row_ptr + at, mask=middle & exists, other=0.0).to(tl.float32)
            pixels_right = tl.load(row_ptr + at + channels, mask=right & exists, other=0.0).to(tl.float32)
            value = above + bias
            value += pixels_left * tl.load(kernel + 6, mask=valid, other=0.0).to(tl.float32)[None, :]
            value += pixels * tl.load(kernel + 7, mask=valid, other=0.0).to(tl.float32)[None, :]
            value += pixels_right * tl.load(kernel + 8, mask=valid, other=0.0).to(tl.float32)[None, :]
            above = current
            above += pixels_left * tl.load(kernel + 3, mask=valid, other=0.0).to(tl.float32)[None, :]
            above += pixels * tl.load(kernel + 4, mask=valid, other=0.0).to(tl.float32)[None, :]
            above += pixels_right * tl.load(kernel + 5, mask=valid, other=0.0).to(tl.float32)[None, :]
            current = pixels_left * tl.load(kernel, mask=valid, other=0.0).to(tl.float32)[None, :]
            current += pixels * tl.load(kernel + 1, mask=valid, other=0.0).to(tl.float32)[None, :]
            current += pixels_right * tl.load(kernel + 2, mask=valid, other=0.0).to(tl.float32)[None, :]
            row = first + step - 2
            inner = 0.7978845608028654 * (value + 0.044715 * value * value * value)
            # tanh(z) = 1 - 2 / (exp(2z) + 1)
            result = value * (1.0 - 1.0 / (tl.exp(2.0 * inner) + 1.0))
            tl.store(
                out_ptr + row * width * channels + at, result.to(DTYPE), mask=middle & (step >= 2) & (row < rows)
            )

    @triton.jit
    def _padded_kernel(
        x_ptr, weight_ptr, bias_ptr, gain_ptr, shift_ptr, out_ptr,
        x_top, x_left, x_stride, out_top, out_left, out_width, height, width,
        cell_top, cell_left, cell_columns, cell_size, channels,
        UPSAMPLE: tl.constexpr, CELLS: tl.constexpr, DTYPE: tl.constexpr, BLOCK_X: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        """
        Convolution input over any pixel rectangle of an image, zero outside the image: SiLU of the activations after
        a channel affine map and (CELLS) a map per latent cell, or the activations enlarged 2x (UPSAMPLE, nearest).
        """
        y = out_top + tl.program_id(0)
        column = tl.program_id(1) * BLOCK_X + tl.arange(0, BLOCK_X)
        channel = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        x = out_left + column
        inside = ((y >= 0) & (y < height) & (x >= 0) & (x < width) & (column < out_width))[:, None]
        if UPSAMPLE:
            at = (y // 2 - x_top) * x_stride + (x // 2 - x_left) * channels
            result = tl.load(x_ptr + at[:, None] + channel[None, :], mask=inside, other=0.0)
        else:
            at = (y - x_top) * x_stride + (x - x_left) * channels
            value = tl.load(x_ptr + at[:, None] + channel[None, :], mask=inside, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + channel).to(tl.float32)[None, :]
            value = value * weight + tl.load(bias_ptr + channel).to(tl.float32)[None, :]
            if CELLS:
                cell = ((y // cell_size - cell_top) * cell_columns + x // cell_size - cell_left) * channels
                gain = tl.load(gain_ptr + cell[:, None] + channel[None, :], mask=inside, other=0.0).to(tl.float32)
                shift = tl.load(shift_ptr + cell[:, None] + channel[None, :], mask=inside, other=0.0).to(tl.float32)
                value = value * gain + shift
            # outside the image: the convolution pads with zeros
            value = tl.where(inside, value, 0.0)
            result = (value / (1.0 + tl.exp(-value))).to(DTYPE)
        target = ((y - out_top) * out_width + column)[:, None] * channels + channel[None, :]
        tl.store(out_ptr + target, result, mask=(column < out_width)[:, None])

    TRITON_DTYPES = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}


def linear(values: torch.Tensor, layer: nn.Linear | nn.Conv2d) -> torch.Tensor:
    """
    args:
        values: [..., C], channels last
        layer: linear layer or 1x1 convolution
    """
    weight = layer.weight.flatten(1)
    if values.dtype == torch.float16:
        return comfy_kitchen.fp16_linear(values, weight, layer.bias)
    return functional.linear(values, weight, layer.bias)


def adaln(values: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """LayerNorm(values) * (1 + scale) + shift; values: [..., D], scale and shift: [D]"""
    return comfy_kitchen.adaln(values, scale, shift, 1e-6)


def window_attention(
    qkv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    bias: torch.Tensor,
    row_offset: int,
    column_offset: int,
) -> torch.Tensor:
    """
    args:
        qkv: [H, W, 3D], contiguous
        query_weight, key_weight: [head_dim], RMS norm weights
        bias: [heads, 64, 64], relative position bias
        row_offset, column_offset: tokens of the first window that lie before the first row / column
    returns:
        attended: [H, W, D]
    """
    height, width, channels = qkv.shape
    heads, dim = bias.shape[0], channels // 3
    rows, columns = -(-(height + row_offset) // WINDOW), -(-(width + column_offset) // WINDOW)
    out = qkv.new_empty(height, width, dim)
    _window_attention_kernel[(rows * columns, heads)](
        qkv, query_weight, key_weight, bias.contiguous(), out, height, width, dim, row_offset, column_offset, columns,
        HEAD_DIM=dim // heads, DTYPE=TRITON_DTYPES[qkv.dtype], num_warps=4,
    )
    return out


def depthwise_gelu(carry: torch.Tensor, hidden: torch.Tensor, conv: nn.Conv2d, rows: int, top: int) -> torch.Tensor:
    """
    args:
        carry: [c, W, F], rows before `hidden` (c may be 0)
        hidden: [h, W, F]; rows beyond carry + hidden are zero
        conv: depthwise 3x3 convolution with padding 1
        rows: output rows
        top: input row (in carry + hidden) of the first output row
    returns:
        activated: [rows, W, F]
    """
    _, width, channels = hidden.shape
    out = hidden.new_empty(rows, width, channels)
    block_rows, block_x, block_c = 16, 32, 64
    _depthwise_gelu_kernel[(-(-rows // block_rows), -(-width // block_x), -(-channels // block_c))](
        carry, hidden, conv.weight.contiguous(), conv.bias, out,
        carry.shape[0], hidden.shape[0], rows, width, channels, top,
        DTYPE=TRITON_DTYPES[hidden.dtype], ROWS=block_rows, BLOCK_X=block_x, BLOCK_C=block_c, num_warps=4,
    )
    return out


Extent = tuple[int, int]  # [start, end) of rows or columns in pixels of one image level


def grow(extent: Extent, amount: int, limit: int) -> Extent:
    return max(0, extent[0] - amount), min(limit, extent[1] + amount)


@dataclass(frozen=True)
class Patch:
    """
    Activations of a rectangle of an image level.

    values: [h, w, C]; top, left: position of the rectangle; height, width: extent of the whole level in pixels
    """

    values: torch.Tensor
    top: int
    left: int
    height: int
    width: int

    @classmethod
    def whole(cls, features: torch.Tensor) -> "Patch":
        """features: [1, C, H, W] of a complete level"""
        values = features[0].permute(1, 2, 0).contiguous()
        return cls(values, 0, 0, *values.shape[:2])

    def crop(self, rows: Extent, columns: Extent) -> torch.Tensor:
        return self.values[rows[0] - self.top : rows[1] - self.top, columns[0] - self.left : columns[1] - self.left]

    def images(self) -> torch.Tensor:
        """returns: [1, C, h, w], channels last"""
        return self.values.permute(2, 0, 1)[None]


@dataclass(frozen=True)
class Modulation:
    """
    values * weight + bias per channel, then * gain + shift per latent cell.

    weight, bias: [C]
    gain, shift: [h, w, C], contiguous, of the cells from (top, left); None = channel map only
    cell_size: pixels per cell at the modulated level
    """

    weight: torch.Tensor
    bias: torch.Tensor
    gain: torch.Tensor | None = None
    shift: torch.Tensor | None = None
    top: int = 0
    left: int = 0
    cell_size: int = 1


def _launch_padded(patch: Patch, rows: Extent, columns: Extent, factor: int, tensors: tuple, cells: tuple, flags: dict):
    values = patch.values
    channels = values.shape[2]
    out = values.new_empty(rows[1] - rows[0] + 2, columns[1] - columns[0] + 2, channels)
    block_x, block_c = 32, 64
    _padded_kernel[(out.shape[0], -(-out.shape[1] // block_x), channels // block_c)](
        values, *tensors, out, patch.top, patch.left, values.stride(0), rows[0] - 1, columns[0] - 1, out.shape[1],
        patch.height * factor, patch.width * factor, *cells, channels,
        **flags, DTYPE=TRITON_DTYPES[values.dtype], BLOCK_X=block_x, BLOCK_C=block_c, num_warps=4,
    )
    return out


def modulated(patch: Patch, rows: Extent, columns: Extent, modulation: Modulation) -> torch.Tensor:
    """
    Input of a 3x3 convolution with the outputs `rows` x `columns`: SiLU of the modulated patch for these plus one
    pixel on every side, zero outside the level.

    returns:
        values: [rows + 2, columns + 2, C]
    """
    weight, bias, gain, shift = modulation.weight, modulation.bias, modulation.gain, modulation.shift
    if gain is None:
        return _launch_padded(
            patch, rows, columns, 1, (weight, bias, weight, bias), (0, 0, 1, 1), {"UPSAMPLE": False, "CELLS": False}
        )
    cells = (modulation.top, modulation.left, gain.shape[1], modulation.cell_size)
    return _launch_padded(
        patch, rows, columns, 1, (weight, bias, gain, shift), cells, {"UPSAMPLE": False, "CELLS": True}
    )


def enlarged(patch: Patch, rows: Extent, columns: Extent) -> torch.Tensor:
    """As `modulated`, for the patch enlarged 2x (nearest); rows and columns count enlarged pixels."""
    values = patch.values
    return _launch_padded(patch, rows, columns, 2, (values,) * 4, (0, 0, 1, 1), {"UPSAMPLE": True, "CELLS": False})


def convolve(values: torch.Tensor, conv: nn.Conv2d, residual: torch.Tensor | None = None) -> torch.Tensor:
    """
    3x3 convolution without padding, plus the residual.

    args:
        values: [h, w, C]
        residual: [h - 2, w - 2, K] or None
    returns:
        output: [h - 2, w - 2, K], contiguous
    """
    images = values.permute(2, 0, 1)[None]
    if residual is not None:
        residual = residual.permute(2, 0, 1)[None]
    if values.dtype == torch.float16 and conv.out_channels % 8 == 0:
        if residual is not None:
            residual = residual.unsqueeze(2)
        output = comfy_kitchen.fp16_conv3d(images.unsqueeze(2), conv.weight.unsqueeze(2), conv.bias, residual)[:, :, 0]
    else:
        output = functional.conv2d(images, conv.weight, conv.bias)
        if residual is not None:
            output += residual
    return output[0].permute(1, 2, 0).contiguous()
