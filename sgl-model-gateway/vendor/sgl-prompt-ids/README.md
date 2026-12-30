# sgl-prompt-ids

Chat prompt ids for DeepSeek-V4/V4.1 (and the other renderers upstream verifies), computed the way the SGLang engine computes them. The PD router uses them to send `input_ids` to both workers (`--input-ids-tokenizer-dir`), so neither worker renders or tokenizes the chat again.

## Provenance
Adapted from sglang (sgl-project/sglang) `sgl-router/src/tokenizer/` at commit 60d23a1ef6c6791cfe9a70d26666fe45c3f03a03. sgl-router is an unpublished, binary-first crate: depending on it would compile the whole upstream router into the gateway, so the module is copied and cut down here.
- `src/tokenizer/{adapter,chat_formatter,kimi,stats}.rs` come from `sgl-router/src/tokenizer/`. They are unchanged, except that:
  - their `#[cfg(test)]` modules are dropped: those need upstream's fixtures, and upstream runs them;
  - `adapter.rs`'s two Hugging Face Hub functions (`download_repo_file`, `list_repo_files`) are replaced by local-only stubs: the router reads tokenizer files from a local directory only and never calls the Hub.
- `src/tokenizer/mod.rs` holds the items of upstream's `tokenizer/mod.rs` that the four files use: `ForwardingScope`, `MEDIA_TOKENS`, `tag_images`, `media_tag`.
- `src/config.rs` holds the two config types (`TokenizerBackend`, `TokenizerConfig`), without clap.
- `src/lib.rs` (`PromptEncoder`) is new: load, encode (with or without the L1 cache), L1 counters.
- `sglang-processor` is a git dependency on sglang `rust/sglang-processor` at the same commit, features `render` and `tokenizer` only.

## Parity
Checked against our engine's Python path (confidential-sglang 2f18f91b70: `serving_deepseek_recipe.py` with deepseek-recipe 0.2.0, tokenizers 0.23.2) using the 1214 checkpoint tokenizer.
- 62 fixtures: real code up to ~396k tokens, multi-turn, thinking on/off, tools and tool results, reasoning history, special-token spellings, CJK/emoji, roles, continue_final_message, efforts, response_format.
- 60 identical; 2 (integer reasoning budgets 30/"75") are refused by the renderer. The router then sends no ids and the engine renders them.
