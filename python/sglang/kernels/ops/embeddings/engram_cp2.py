"""Triton gather of 2-bit CP (trellis-coded) DeepSeek-V4.1 Engram rows.

A row of DIM values is one tail-biting record of QTIP's HYB bitshift trellis (16-bit
state, two values and four new bits per step): DIM * 2 bits stored as DIM // 8 uint16
words, most significant bit first, and one bf16 scale. The state of step t is the 16
bits starting at bit 4 * t, wrapping past the end of the record. A state s decodes to
the pair tlut[(h >> 6) & 511] with h = (s + 1) * s, the first value negated when bit
15 of h is set; the row is the concatenated pairs times the scale.
"""

import torch
import triton
import triton.language as tl

CP2_TLUT_ROWS = 512


def cp2_code_bytes(dim: int) -> int:
    """Bytes of trellis codes per row: 2 bits per value."""
    return dim // 4


@triton.jit
def _cp2_rows(code_base, scale_base, tlut_ptr, row, row_ok, offs, DIM: tl.constexpr):
    # fp32 values at columns `offs` ([1, DIM]) of rows `row` ([R, 1] int64), whose
    # codes / bf16 scales start at byte addresses `code_base` / `scale_base`.
    WORDS: tl.constexpr = DIM // 8
    first_bit = (offs // 2) * 4
    w0 = first_bit // 16
    w1 = (w0 + 1) % WORDS
    codes = (code_base + row * (WORDS * 2)).to(tl.pointer_type(tl.uint16))
    hi = tl.load(codes + w0, mask=row_ok, other=0).to(tl.uint32)
    lo = tl.load(codes + w1, mask=row_ok, other=0).to(tl.uint32)
    state = (((hi << 16) | lo) >> (16 - first_bit % 16).to(tl.uint32)) & 0xFFFF
    # (s + 1) * s < 2**32 for a 16-bit s, so uint32 is exact.
    h = (state + 1) * state
    comp = offs % 2
    v = tl.load(
        tlut_ptr + ((h >> 6) & 511).to(tl.int32) * 2 + comp, mask=row_ok, other=0.0
    )
    v = tl.where((comp == 0) & (((h >> 15) & 1) == 1), -v, v)
    scale = tl.load(
        (scale_base + row * 2).to(tl.pointer_type(tl.bfloat16)), mask=row_ok, other=0.0
    ).to(tl.float32)
    return v * scale


@triton.jit
def _engram_cp2_gather_kernel(
    code_ptr,
    scale_ptr,
    tlut_ptr,
    ids_ptr,
    out_ptr,
    row_lo,
    row_hi,
    n,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = row < n
    idx = tl.load(ids_ptr + row, mask=valid, other=0).to(tl.int64)
    owned = valid & (idx >= row_lo) & (idx < row_hi)
    local = tl.where(owned, idx - row_lo, 0)
    offs = tl.arange(0, DIM)
    vals = _cp2_rows(
        code_ptr.to(tl.int64),
        scale_ptr.to(tl.int64),
        tlut_ptr,
        local[:, None],
        owned[:, None],
        offs[None, :],
        DIM,
    )
    out = tl.where(owned[:, None], vals, 0.0)
    tl.store(
        out_ptr + row[:, None] * DIM + offs[None, :],
        out.to(tl.bfloat16),
        mask=valid[:, None],
    )


def engram_cp2_gather(
    codes: torch.Tensor,
    scales: torch.Tensor,
    tlut: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    row_lo: int = 0,
) -> torch.Tensor:
    """Decode rows ``ids`` ([N] int) of a local CP2 table into ``out`` ([N, dim] bf16).

    ``codes`` ([rows, dim // 8] uint16) and ``scales`` ([rows] bf16) hold global rows
    [row_lo, row_lo + rows); ids outside that range produce zero rows. ``tlut`` is the
    [512, 2] fp32 lookup table.
    """
    rows, words = codes.shape
    dim = words * 8
    assert codes.dtype == torch.uint16 and codes.is_contiguous(), codes.dtype
    assert scales.dtype == torch.bfloat16 and scales.shape == (rows,)
    assert tlut.dtype == torch.float32 and tlut.shape == (CP2_TLUT_ROWS, 2)
    assert tlut.is_contiguous() and ids.is_contiguous()
    assert out.dtype == torch.bfloat16 and out.shape == (ids.numel(), dim)
    n = ids.numel()
    if n:
        per_program = 8
        _engram_cp2_gather_kernel[(triton.cdiv(n, per_program),)](
            codes,
            scales,
            tlut,
            ids,
            out,
            row_lo,
            row_lo + rows,
            n,
            DIM=dim,
            ROWS=per_program,
        )
    return out


@triton.jit
def _engram_cp2_gather_peer_kernel(
    ids_ptr,
    ids_stride,
    out_ptr,
    code_bias_ptr,
    scale_bias_ptr,
    starts_ptr,
    tlut_ptr,
    n_cols,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    LOG2_WORLD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col_ok = cols < n_cols
    idx = tl.load(ids_ptr + tok * ids_stride + cols, mask=col_ok, other=0).to(tl.int64)
    # Owner = the last shard whose first row is <= idx; starts is padded to a power
    # of two with int64 max, so the search never runs past a real shard.
    owner = tl.zeros([ROWS], dtype=tl.int32)
    for step in tl.static_range(LOG2_WORLD):
        probe = owner + (1 << (LOG2_WORLD - 1 - step))
        start = tl.load(starts_ptr + probe)
        owner = tl.where(start <= idx, probe, owner)
    offs = tl.arange(0, DIM)
    out = _cp2_rows(
        tl.load(code_bias_ptr + owner)[:, None],
        tl.load(scale_bias_ptr + owner)[:, None],
        tlut_ptr,
        idx[:, None],
        col_ok[:, None],
        offs[None, :],
        DIM,
    )
    out = tl.where(out == 0.0, 0.0, out)
    dst = out_ptr + (tok * n_cols + cols)[:, None].to(tl.int64) * DIM + offs[None, :]
    tl.store(dst, out.to(tl.bfloat16), mask=col_ok[:, None])


def engram_cp2_gather_peer(
    ids: torch.Tensor,
    out: torch.Tensor,
    code_bias: torch.Tensor,
    scale_bias: torch.Tensor,
    starts: torch.Tensor,
    tlut: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """Gather ``ids`` ([T, C] int, unit column stride) into ``out`` ([T, C, dim] bf16,
    contiguous), decoding each row from the CP2 shard that owns it.

    ``starts`` ([P] int64, P a power of two) holds each shard's first global row,
    padded with int64 max; ``code_bias`` / ``scale_bias`` ([P] int64) are each shard's
    code / bf16 scale base address minus its first row's offset, so a shard in this
    GPU's memory or a peer mapping over NVLink is addressed by the global id.
    """
    assert ids.dim() == 2 and ids.stride(1) == 1, (ids.shape, ids.stride())
    assert ids.dtype in (torch.int32, torch.int64)
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert out.shape == (*ids.shape, dim), (out.shape, ids.shape)
    assert tlut.dtype == torch.float32 and tlut.shape == (CP2_TLUT_ROWS, 2)
    world = starts.numel()
    assert world & (world - 1) == 0, world
    t, c = ids.shape
    if t and c:
        rows = 8
        _engram_cp2_gather_peer_kernel[(t, triton.cdiv(c, rows))](
            ids,
            ids.stride(0),
            out,
            code_bias,
            scale_bias,
            starts,
            tlut,
            c,
            DIM=dim,
            ROWS=rows,
            LOG2_WORLD=world.bit_length() - 1,
            num_warps=4,
        )
    return out
