# dynamo-tokenizers 5.0.0 (patched)

The crates.io release of dynamo-tokenizers 5.0.0 (ai-dynamo/frontend-crates), limited to the files the router compiles, wired in through `[patch.crates-io]` in `sgl-model-gateway/Cargo.toml`. `python3 verify.py` downloads the crate, checks its sha256 against the crates.io index and compares every file here with it.

Patched files:
- `Cargo.toml`: the `sentencepiece` (C++) and `basetenkenizer` (pcre2, C) dependencies and the `baseten` feature are removed; the default features become `parallel`, `hf` (fastokens, which brings pcre2, only when a dependent asks for it).
- `src/lib.rs`: `mod ergo`, its re-export and the Ergo branch of `create_tokenizer_from_file_with_options` are under `#[cfg(feature = "ergo")]`, a feature that does not exist, so the sentencepiece backend is not compiled. The `baseten` code was already under `#[cfg(feature = "baseten")]`.

Not copied (not compiled with these features): `src/ergo.rs`, `src/basetenkenizer.rs`, `README.md`, `Cargo.toml.orig`, `Cargo.lock`, `.cargo_vcs_info.json`, `.cargo-ok`.

The router only loads Hugging Face `tokenizer.json` files. Drop the patch and this directory once upstream makes these backends optional, or when moving to a newer version.
