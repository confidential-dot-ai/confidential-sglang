# smg-wasm 1.0.0 (vendored)

Source: https://crates.io/crates/smg-wasm/1.0.0 (Apache-2.0,
https://github.com/lightseekorg/smg). Used through `[patch.crates-io]` in
`sgl-model-gateway/Cargo.toml`.

One change: `lru` 0.18.2 instead of 0.16 (RUSTSEC-2026-0253). Drop this
copy when the router moves to an upstream smg-wasm release on lru 0.18.
