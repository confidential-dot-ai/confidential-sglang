"""Build a DeepSeek-V4.1 CP2 checkpoint: a base checkpoint with its Engram lookup
tables replaced by 2-bit CP (trellis) tables.

    pack_engram_cp2.py --base DIR --cp2 DIR --out DIR

Every base file, subdirectories included, is kept byte for byte (hard-linked
when on the same mount, else copied) except:

- the Engram shards, rewritten without `layers.{L}.engram.embed.{weight,scale}`;
  the other Engram tensors (q_weight, k_weight, wkv.*) stay in them;
- model.safetensors.index.json, without those tensors and with the new total_size;
- config.json, with quantization_config.engram_embed_quant = "cp2".

The CP2 files (cp2_index.json, cp2_tlut.safetensors, the shards cp2_index.json
names, and cp2_config.json / cp2_stats.json / cp2.py when present) are added beside
them. The weight index does not list the CP2 shards: the weight
loader skips them, and SGLang's Engram layer reads them through cp2_index.json
(python/sglang/srt/layers/engram_cp2.py).
"""

import argparse
import json
import os
import shutil
from pathlib import Path

INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
CP2_FORMAT = "cp2-hyb-L16-K2-V2-Q9-tailbiting"
CP2_REQUIRED = ("cp2_index.json", "cp2_tlut.safetensors")
CP2_OPTIONAL = ("cp2_config.json", "cp2_stats.json", "cp2.py")
TABLE_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")


def is_table(name: str) -> bool:
    return name.endswith(TABLE_SUFFIXES)


def check_cp2(config: dict, cp2_index: dict) -> None:
    """The CP2 tables cover exactly the checkpoint's Engram layers and shapes."""
    text = {**config.get("text_config", {}), **config}
    layers = text.get("engram_layer_ids") or []
    rows = text.get("engram_num_embeddings") or []
    dim = text.get("engram_head_dim")
    if cp2_index.get("format") != CP2_FORMAT:
        raise ValueError(f"cp2_index.json format {cp2_index.get('format')!r}")
    have = {int(k) for k in cp2_index["layers"]}
    if have != set(layers):
        raise ValueError(f"CP2 layers {sorted(have)}, checkpoint Engram layers {layers}")
    for layer, n in zip(layers, rows):
        entry = cp2_index["layers"][str(layer)]
        if (entry["rows"], entry["dim"]) != (n, dim):
            raise ValueError(
                f"CP2 layer {layer} is {entry['rows']} x {entry['dim']}, "
                f"the checkpoint's table {n} x {dim}"
            )
        if entry["shards"][0]["row_start"] != 0 or entry["shards"][-1]["row_end"] != n:
            raise ValueError(f"CP2 layer {layer}: shards do not cover [0, {n})")
        for a, b in zip(entry["shards"], entry["shards"][1:]):
            if a["row_end"] != b["row_start"]:
                raise ValueError(f"CP2 layer {layer}: gap or overlap at row {a['row_end']}")


def cp2_files(cp2_index: dict, cp2_dir: Path) -> list[str]:
    """The files of a CP2 table directory; every required one must be there."""
    shards = sorted(
        {s["file"] for e in cp2_index["layers"].values() for s in e["shards"]}
    )
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"cp2_index.json: shard {name!r} is not a .safetensors file name")
    for name in (*CP2_REQUIRED, *shards):
        if not (cp2_dir / name).is_file():
            raise ValueError(f"{cp2_dir} has no {name}")
    return [*CP2_REQUIRED, *shards, *(n for n in CP2_OPTIONAL if (cp2_dir / n).is_file())]


def check_cp2_dir(config: dict, cp2_dir: Path) -> dict:
    """Check a CP2 table directory against a checkpoint's config, headers only."""
    cp2_index = json.loads((cp2_dir / "cp2_index.json").read_text())
    check_cp2(config, cp2_index)
    for name in cp2_files(cp2_index, cp2_dir):
        if name.endswith(".safetensors"):
            try:
                header, start = read_header(cp2_dir / name)
            except ValueError as exc:
                raise ValueError(f"{cp2_dir / name} is truncated or not safetensors") from exc
            end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
            if (cp2_dir / name).stat().st_size != start + end:
                raise ValueError(f"{cp2_dir / name} is truncated")
    return cp2_index


def place(src, dst) -> None:
    """Hard link src to dst when possible, else copy it; replaces any other dst."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_header(shard: Path) -> tuple[dict, int]:
    """A safetensors file's JSON header and the offset its data starts at."""
    with open(shard, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def table_bytes(shard: Path) -> int:
    """Data bytes of the Engram tables in a safetensors shard, from its header."""
    header, _ = read_header(shard)
    return sum(
        v["data_offsets"][1] - v["data_offsets"][0]
        for k, v in header.items()
        if k != "__metadata__" and is_table(k)
    )


def rewrite_shard(src: Path, dst: Path) -> None:
    """Copy a safetensors shard without its Engram tables, byte for byte otherwise
    (tensor bytes are copied, never decoded)."""
    header, data_start = read_header(src)
    kept = sorted(
        ((k, v) for k, v in header.items() if k != "__metadata__" and not is_table(k)),
        key=lambda kv: kv[1]["data_offsets"][0],
    )
    new_header, offset = {}, 0
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    for name, info in kept:
        size = info["data_offsets"][1] - info["data_offsets"][0]
        new_header[name] = {**info, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(new_header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # The data stays 8-byte aligned.
    tmp = dst.with_suffix(".tmp")
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        fout.write(len(raw).to_bytes(8, "little") + raw)
        for _, info in kept:
            begin, end = info["data_offsets"]
            fin.seek(data_start + begin)
            remaining = end - begin
            while remaining:
                chunk = fin.read(min(remaining, 64 << 20))
                fout.write(chunk)
                remaining -= len(chunk)
    tmp.replace(dst)


def write_json(path: Path, value: dict) -> None:
    # Replaced, not rewritten in place: an existing file may be a hard link to the base's.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def pack(base: Path, cp2_dir: Path, out: Path) -> dict:
    target = out.resolve()
    if target.is_relative_to(base.resolve()) or target == cp2_dir.resolve():
        raise ValueError(f"--out {out} must be outside --base and not --cp2: choose a new directory")
    config = json.loads((base / CONFIG).read_text())
    index = json.loads((base / INDEX).read_text())
    cp2_names = cp2_files(check_cp2_dir(config, cp2_dir), cp2_dir)
    clash = sorted({p.name for p in base.iterdir()} & set(cp2_names))
    if clash:
        raise ValueError(f"The CP2 tables would replace base files: {clash}")
    weight_map = index["weight_map"]
    tables = sorted(k for k in weight_map if is_table(k))
    if not tables:
        raise ValueError("The base checkpoint has no Engram tables to replace")
    rewritten = sorted({weight_map[k] for k in tables})
    out.mkdir(parents=True, exist_ok=True)

    for src in sorted(base.iterdir()):
        if src.is_dir():
            shutil.copytree(src, out / src.name, copy_function=place, dirs_exist_ok=True)
        elif src.name not in (CONFIG, INDEX, *rewritten):
            place(src, out / src.name)
    dropped = 0
    for name in rewritten:
        dropped += table_bytes(base / name)
        rewrite_shard(base / name, out / name)
    for name in cp2_names:
        place(cp2_dir / name, out / name)

    new_map = {k: v for k, v in weight_map.items() if not is_table(k)}
    metadata = dict(index.get("metadata", {}))
    if "total_size" in metadata:
        metadata["total_size"] = metadata["total_size"] - dropped
    write_json(out / INDEX, {**index, "metadata": metadata, "weight_map": new_map})
    quant = dict(config.get("quantization_config") or {})
    quant["engram_embed_quant"] = "cp2"
    write_json(out / CONFIG, {**config, "quantization_config": quant})
    return dict(rewritten=rewritten, dropped_tensors=tables, dropped_bytes=dropped)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", type=Path, required=True, help="fp8 checkpoint, e.g. 1214")
    p.add_argument("--cp2", type=Path, required=True, help="directory with cp2_index.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(pack(args.base, args.cp2, args.out), indent=2))


if __name__ == "__main__":
    main()
