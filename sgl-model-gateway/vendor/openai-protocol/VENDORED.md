# openai-protocol 1.0.0 (vendored)

Source: https://crates.io/crates/openai-protocol/1.0.0 (Apache-2.0,
https://github.com/lightseekorg/smg). Used through `[patch.crates-io]` in
`sgl-model-gateway/Cargo.toml`.

Changes: `ChatCompletionRequest.forced_text: Option<String>`
(`src/chat.rs`), so the router forwards Oracle-decoding requests to the
workers, and `StreamOptions.continuous_usage_stats: Option<bool>`
(`src/common.rs`), so the workers send usage in every chunk when the
confidential gateway asks for it. Drop this copy when the upstream crate carries the field or a
catch-all for unknown fields.
