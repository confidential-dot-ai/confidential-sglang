"""pack_engram_cp2.py: the CP2 checkpoint SGLang loads (engram_embed_quant cp2)."""

import importlib.util
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pack_engram_cp2", Path(__file__).with_name("pack_engram_cp2.py")
)
pack_engram_cp2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack_engram_cp2)

ROWS, DIM = 10, 256
Q_WEIGHT = struct.pack("<3f", 7.0, 8.0, 9.0)


def write_safetensors(path: Path, tensors: dict, metadata=None) -> None:
    """tensors: name -> (dtype, shape, bytes), written in order."""
    header, data = {}, b""
    if metadata:
        header["__metadata__"] = metadata
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    blob = json.dumps(header).encode()
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + data)


def read_safetensors(path: Path) -> dict:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    meta = header.pop("__metadata__", None)
    return meta, {k: raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]
                  for k, v in header.items()}


def write_base(base: Path) -> None:
    write_safetensors(base / "model-1.safetensors",
                      {"layers.0.ffn.w1": ("F32", [4, 4], b"\1" * 64)})
    write_safetensors(
        base / "model-2.safetensors",
        {
            "layers.1.engram.embed.weight": ("F8_E4M3", [ROWS, DIM], b"\2" * ROWS * DIM),
            "layers.1.engram.embed.scale": ("F8_E8M0", [ROWS, DIM // 32], b"\3" * (ROWS * DIM // 32)),
            "layers.1.engram.q_weight": ("F32", [3], Q_WEIGHT),
        },
        metadata={"format": "pt"},
    )
    weight_map = {
        "layers.0.ffn.w1": "model-1.safetensors",
        "layers.1.engram.embed.weight": "model-2.safetensors",
        "layers.1.engram.embed.scale": "model-2.safetensors",
        "layers.1.engram.q_weight": "model-2.safetensors",
    }
    total = 4 * 4 * 4 + ROWS * DIM + ROWS * DIM // 32 + 3 * 4
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    (base / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v41",
        "engram_layer_ids": [1],
        "engram_num_embeddings": [ROWS],
        "engram_head_dim": DIM,
        "quantization_config": {"quant_method": "fp8"},
    }))
    (base / "tokenizer.json").write_text("{}")
    (base / "README.md").write_text("base card")
    (base / "encoding").mkdir()
    (base / "encoding" / "encoding_dsv4.py").write_text("# chat encoding")


def write_cp2(cp2: Path, rows: int = ROWS, fill: bytes = b"\4") -> None:
    shards = [
        {"file": "engram-cp2-L1-00-of-02.safetensors", "row_start": 0, "row_end": 4},
        {"file": "engram-cp2-L1-01-of-02.safetensors", "row_start": 4, "row_end": rows},
    ]
    for s in shards:
        n = s["row_end"] - s["row_start"]
        write_safetensors(cp2 / s["file"], {
            "layers.1.engram.embed.cp2_codes": ("U16", [n, DIM // 8], fill * (n * DIM // 4)),
            "layers.1.engram.embed.cp2_scale": ("BF16", [n], fill * (n * 2)),
        })
    write_safetensors(cp2 / "cp2_tlut.safetensors", {"cp2_tlut": ("F32", [512, 2], fill * 4096)})
    (cp2 / "cp2_stats.json").write_text("{}")
    (cp2 / "README.md").write_text("cp2 card")
    (cp2 / "cp2_index.json").write_text(json.dumps({
        "format": pack_engram_cp2.CP2_FORMAT,
        "tlut": "cp2_tlut.safetensors",
        "layers": {"1": {"tensor_prefix": "layers.1.engram.embed.", "rows": rows,
                         "dim": DIM, "shards": shards}},
    }))


class TestPackEngramCp2(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base, self.cp2, self.out = root / "base", root / "cp2", root / "out"
        self.base.mkdir()
        self.cp2.mkdir()
        write_base(self.base)

    def test_tables_are_replaced_and_everything_else_is_kept(self):
        write_cp2(self.cp2)
        pack_engram_cp2.pack(self.base, self.cp2, self.out)
        config = json.loads((self.out / "config.json").read_text())
        self.assertEqual(config["quantization_config"],
                         {"quant_method": "fp8", "engram_embed_quant": "cp2"})
        index = json.loads((self.out / "model.safetensors.index.json").read_text())
        # The weight loader must see neither the fp8 tables nor the CP2 shards.
        self.assertEqual(sorted(index["weight_map"]),
                         ["layers.0.ffn.w1", "layers.1.engram.q_weight"])
        self.assertEqual(index["metadata"]["total_size"], 4 * 4 * 4 + 3 * 4)
        meta, tensors = read_safetensors(self.out / "model-2.safetensors")
        self.assertEqual(meta, {"format": "pt"})
        self.assertEqual(tensors, {"layers.1.engram.q_weight": Q_WEIGHT})
        # The base's subdirectories come along, and its model card is not replaced.
        self.assertEqual((self.out / "README.md").read_text(), "base card")
        self.assertEqual((self.out / "encoding" / "encoding_dsv4.py").read_text(), "# chat encoding")
        for name in ("model-1.safetensors", "tokenizer.json", "encoding/encoding_dsv4.py"):
            self.assertEqual(os.stat(self.out / name).st_ino, os.stat(self.base / name).st_ino)
        for name in ("cp2_index.json", "cp2_tlut.safetensors", "cp2_stats.json",
                     "engram-cp2-L1-00-of-02.safetensors",
                     "engram-cp2-L1-01-of-02.safetensors"):
            self.assertTrue((self.out / name).is_file(), name)

    def test_tables_that_do_not_match_the_checkpoint_are_refused(self):
        write_cp2(self.cp2, rows=ROWS + 1)
        with self.assertRaisesRegex(ValueError, "the checkpoint's table"):
            pack_engram_cp2.pack(self.base, self.cp2, self.out)
        self.assertFalse(self.out.exists())

    def test_an_output_that_would_overwrite_an_input_is_refused(self):
        """--out equal to --base would strip the base's only copy of its fp8 tables."""
        write_cp2(self.cp2)
        for out in (self.base, self.base / "sub", self.cp2, self.base / ".." / "base"):
            with self.subTest(out=out), self.assertRaisesRegex(ValueError, "new directory"):
                pack_engram_cp2.pack(self.base, self.cp2, out)
        _, tensors = read_safetensors(self.base / "model-2.safetensors")
        self.assertEqual(tensors["layers.1.engram.embed.weight"], b"\2" * ROWS * DIM)
        self.assertFalse((self.base / "sub").exists())

    def test_packing_again_takes_the_new_tables_and_leaves_the_base_alone(self):
        """Regenerated tables have the same size, and --out may hold hard links to the
        base's own config, which must not be written through."""
        write_cp2(self.cp2)
        self.out.mkdir()
        os.link(self.base / "config.json", self.out / "config.json")
        pack_engram_cp2.pack(self.base, self.cp2, self.out)
        self.assertNotIn("engram_embed_quant", (self.base / "config.json").read_text())
        new = self.cp2.with_name("cp2-new")
        new.mkdir()
        write_cp2(new, fill=b"\5")
        pack_engram_cp2.pack(self.base, new, self.out)
        for name in ("cp2_tlut.safetensors", "engram-cp2-L1-00-of-02.safetensors"):
            self.assertEqual((self.out / name).read_bytes(), (new / name).read_bytes(), name)

    def test_bad_cp2_file_lists_are_refused_before_anything_is_written(self):
        first = "engram-cp2-L1-00-of-02.safetensors"

        def rename(name):
            index = json.loads((self.cp2 / "cp2_index.json").read_text())
            index["layers"]["1"]["shards"][0]["file"] = name
            (self.cp2 / "cp2_index.json").write_text(json.dumps(index))

        def clash():
            os.link(self.cp2 / first, self.cp2 / "model-1.safetensors")
            rename("model-1.safetensors")

        cases = (
            (lambda: rename("encoding/../../escape.safetensors"), "file name"),
            (lambda: rename("tokenizer.json"), "file name"),
            (clash, "replace base files"),
            (lambda: (self.cp2 / first).unlink(), "has no"),
            (lambda: (self.cp2 / "cp2_tlut.safetensors").unlink(), "has no"),
            (lambda: os.truncate(self.cp2 / first, 50), "truncated"),
            (lambda: os.truncate(self.cp2 / first, (self.cp2 / first).stat().st_size - 1), "truncated"),
        )
        for breakage, reason in cases:
            for old in self.cp2.iterdir():
                old.unlink()
            write_cp2(self.cp2)
            breakage()
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                pack_engram_cp2.pack(self.base, self.cp2, self.out)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
