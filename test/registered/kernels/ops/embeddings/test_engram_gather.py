import sys

import pytest
import torch

from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
from sglang.kernels.ops.embeddings import engram_gather as engram_gather_module
from sglang.kernels.ops.embeddings.engram_gather import engram_gather, unpack_mxfp4_rows
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

_DIM = 256
_BLOCK = 32
# E2M1 magnitudes by 3-bit code, from the OCP Microscaling Formats spec.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _packed_table(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (rows, _DIM // 2), dtype=torch.uint8, generator=gen)
    packed[:2] = torch.arange(256, dtype=torch.uint8).view(2, _DIM // 2)
    exps = torch.randint(
        120, 135, (rows, _DIM // _BLOCK), dtype=torch.uint8, generator=gen
    )
    return packed.cuda(), exps.cuda()


def _reference(packed: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_E2M1_VALUES, device=packed.device)[nibbles & 0x7]
    values = torch.where(nibbles >= 8, -magnitude, magnitude)
    scale = torch.exp2(exps.float() - 127).repeat_interleave(_BLOCK, dim=-1)
    return (values * scale).to(torch.bfloat16)


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # torch.equal treats -0.0 and +0.0 as equal; the bits do not.
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_engram_gather_decodes_packed_mxfp4_bit_exactly() -> None:
    """Every E2M1 byte, -0 included, gathers to the spec value, packed or widened."""
    packed, exps = _packed_table(rows=64)
    widened = unpack_mxfp4_rows(packed)
    ids = torch.randperm(packed.shape[0], device="cuda")
    expected = _reference(packed, exps)[ids]
    for table, mxfp4 in ((packed, True), (widened, False)):
        out = torch.empty(ids.numel(), _DIM, dtype=torch.bfloat16, device="cuda")
        engram_gather(
            weight_ptr=table.data_ptr(),
            scale_ptr=exps.data_ptr(),
            ids=ids,
            out=out,
            dim=_DIM,
            block_size=_BLOCK,
            mxfp4=mxfp4,
        )
        _assert_bits_equal(out, expected)


def test_engram_gather_peer_decodes_packed_mxfp4() -> None:
    """The peer kernel decodes packed rows as it reads widened ones."""
    packed, exps = _packed_table(rows=64)
    widened = unpack_mxfp4_rows(packed)
    ids = torch.randperm(packed.shape[0], device="cuda").view(4, -1)
    expected = _reference(packed, exps)[ids]
    # The peer kernel writes every zero as +0.
    expected = torch.where(expected == 0, torch.zeros_like(expected), expected)
    starts = torch.zeros(1, dtype=torch.int64, device="cuda")
    s_bias = torch.tensor([exps.data_ptr()], dtype=torch.int64, device="cuda")
    for table, mxfp4 in ((packed, True), (widened, False)):
        w_bias = torch.tensor([table.data_ptr()], dtype=torch.int64, device="cuda")
        out = torch.empty(*ids.shape, _DIM, dtype=torch.bfloat16, device="cuda")
        engram_gather_peer(
            ids=ids,
            out=out,
            w_bias=w_bias,
            s_bias=s_bias,
            starts=starts,
            dim=_DIM,
            block_size=_BLOCK,
            mxfp4=mxfp4,
        )
        _assert_bits_equal(out, expected)


@pytest.mark.parametrize("rows_per_program", [2, 8, 16])
@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("sort_ids", [False, True])
def test_engram_gather_rows_per_program_bit_exact(
    monkeypatch: pytest.MonkeyPatch, rows_per_program: int, mxfp4: bool, sort_ids: bool
) -> None:
    """Several rows per program give the one-row kernel's bits, ids outside the
    shard and a ragged last program included."""
    packed, exps = _packed_table(rows=1024)
    table = packed if mxfp4 else unpack_mxfp4_rows(packed)
    row_lo, row_hi = 3000, 3000 + table.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(1)

    def gather(rows: int, ids: torch.Tensor) -> torch.Tensor:
        monkeypatch.setattr(
            engram_gather_module, "_gather_rows_per_program", lambda: rows
        )
        out = torch.full(
            (ids.numel(), _DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        engram_gather(
            weight_ptr=table.data_ptr(),
            scale_ptr=exps.data_ptr(),
            ids=ids,
            out=out,
            dim=_DIM,
            block_size=_BLOCK,
            row_lo=row_lo,
            row_hi=row_hi,
            sort_ids=sort_ids,
            mxfp4=mxfp4,
        )
        return out

    for n in (1, 7, 8, 9, 1000, 4099):
        # About a quarter of the ids fall in this shard, as under 4-way DP.
        ids = torch.randint(
            0, 4 * table.shape[0], (n,), device="cuda", generator=gen
        ) + (row_lo - table.shape[0])
        _assert_bits_equal(gather(rows_per_program, ids), gather(1, ids))


def _table(rows: int, mxfp4: bool, *, host: bool):
    gen = torch.Generator().manual_seed(0)
    if mxfp4:
        weight = torch.randint(
            0, 256, (rows, _DIM // 2), dtype=torch.uint8, generator=gen
        )
    else:
        weight = torch.randn(rows, _DIM, generator=gen).to(torch.float8_e4m3fn)
    # Include byte 0 (2**-127, the e8m0 no-zero case) and extreme exponents.
    exps = torch.randint(0, 255, (rows, _DIM // _BLOCK), generator=gen)
    exps[0, 0] = 0
    scale = exps.to(torch.uint8).view(torch.float8_e8m0fnu)
    if host:
        return weight.pin_memory(), scale.pin_memory()
    return weight.cuda(), scale.cuda()


def _dequant(weight: torch.Tensor, scale: torch.Tensor, mxfp4: bool) -> torch.Tensor:
    values = (unpack_mxfp4_rows(weight) if mxfp4 else weight).float()
    values = values.unflatten(-1, (-1, _BLOCK)) * scale.float().unsqueeze(-1)
    return values.flatten(-2).to(torch.bfloat16)


@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("host", [False, True])
def test_gather_reads_host_and_device_tables_and_zeros_unowned_rows(mxfp4, host):
    """A row range [row_lo, row_hi) of a device or pinned host table: owned ids
    match the torch dequantization, the others come out zero."""
    rows, row_lo = 97, 1000
    weight, scale = _table(rows, mxfp4, host=host)
    ids = torch.tensor([1000, 1096, 1048, 999, 1097, 1000, 0], device="cuda")
    out = torch.empty(ids.numel(), _DIM, dtype=torch.bfloat16, device="cuda")
    engram_gather(
        weight.data_ptr(),
        scale.data_ptr(),
        ids,
        out,
        _DIM,
        _BLOCK,
        row_lo=row_lo,
        row_hi=row_lo + rows,
        mxfp4=mxfp4,
    )
    local = (ids - row_lo).cpu()
    owned = (local >= 0) & (local < rows)
    clamped = local.clamp(0, rows - 1)
    want = _dequant(weight.cpu()[clamped], scale.cpu()[clamped], mxfp4)
    want[~owned] = 0
    torch.testing.assert_close(out.cpu(), want, rtol=0, atol=0)


def _cp2_table(rows: int):
    gen = torch.Generator().manual_seed(1)
    codes = torch.randint(0, 1 << 16, (rows, _DIM // 8), generator=gen).to(torch.uint16)
    scales = (torch.rand(rows, generator=gen) + 0.5).to(torch.bfloat16)
    tlut = torch.randn(512, 2, generator=gen)
    return codes.cuda(), scales.cuda(), tlut.cuda()


def _cp2_reference(
    codes: torch.Tensor, scales: torch.Tensor, tlut: torch.Tensor
) -> torch.Tensor:
    # Sequential trellis recursion over the MSB-first bitstream, wrapped for the
    # tail-biting overlap: s_0 = bits[0:16], s_t = (s_{t-1} << 4 | next 4 bits) & 0xFFFF.
    words = codes.cpu().to(torch.int64) & 0xFFFF
    shifts = torch.arange(15, -1, -1)
    bits = ((words.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    bits = torch.cat([bits, bits[:, :12]], dim=1)
    states = [(bits[:, :16] << shifts).sum(-1)]
    for t in range(1, _DIM // 2):
        nibble = (bits[:, 12 + 4 * t : 16 + 4 * t] << torch.arange(3, -1, -1)).sum(-1)
        states.append(((states[-1] << 4) & 0xFFFF) | nibble)
    s = torch.stack(states, dim=1)
    h = (s + 1) * s
    pairs = tlut.cpu()[(h >> 6) & 511].clone()
    pairs[..., 0] *= 1 - 2 * ((h >> 15) & 1)
    rows = pairs.flatten(-2) * scales.cpu().float().unsqueeze(-1)
    return rows.to(torch.bfloat16).cuda()


def test_engram_cp2_gather_matches_the_trellis_recursion() -> None:
    """CP2 rows decode as the tail-biting trellis does, including the wrapped last
    steps; ids outside the table's [row_lo, row_lo + rows) come out as zero rows."""
    from sglang.kernels.ops.embeddings.engram_cp2 import engram_cp2_gather

    codes, scales, tlut = _cp2_table(rows=96)
    row_lo = 1000
    ids = torch.cat(
        [
            torch.randperm(96, device="cuda") + row_lo,
            torch.tensor([0, row_lo + 96], device="cuda"),
        ]
    )
    out = torch.empty(ids.numel(), _DIM, dtype=torch.bfloat16, device="cuda")
    engram_cp2_gather(codes, scales, tlut, ids, out, row_lo=row_lo)
    expected = _cp2_reference(codes, scales, tlut)[ids[:96] - row_lo]
    _assert_bits_equal(out[:96], expected)
    assert not out[96:].any()


def test_engram_cp2_gather_peer_reads_each_row_from_its_owner() -> None:
    """Rows split over two shard buffers (codes, then bf16 scales) gather from the
    shard that owns each id, as from one table."""
    from sglang.kernels.ops.embeddings.engram_cp2 import (
        engram_cp2_gather,
        engram_cp2_gather_peer,
    )

    codes, scales, tlut = _cp2_table(rows=100)
    bounds = ((0, 37), (37, 100))
    shards, starts, code_bias, scale_bias = [], [], [], []
    for lo, hi in bounds:
        rows = hi - lo
        buf = torch.cat(
            [codes[lo:hi].view(torch.uint8).flatten(), scales[lo:hi].view(torch.uint8)]
        )
        shards.append(buf)
        starts.append(lo)
        code_bias.append(buf.data_ptr() - lo * (_DIM // 4))
        scale_bias.append(buf.data_ptr() + rows * (_DIM // 4) - lo * 2)
    ids = torch.randint(0, 100, (5, 16), device="cuda")
    out = torch.empty(5, 16, _DIM, dtype=torch.bfloat16, device="cuda")
    engram_cp2_gather_peer(
        ids,
        out,
        torch.tensor(code_bias, device="cuda"),
        torch.tensor(scale_bias, device="cuda"),
        torch.tensor(starts, device="cuda"),
        tlut,
        _DIM,
    )
    local = torch.empty(ids.numel(), _DIM, dtype=torch.bfloat16, device="cuda")
    engram_cp2_gather(codes, scales, tlut, ids.flatten(), local)
    _assert_bits_equal(out.view(-1, _DIM), local)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
