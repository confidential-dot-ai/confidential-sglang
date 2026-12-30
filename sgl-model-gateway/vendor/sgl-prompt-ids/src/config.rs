//! The two config types the vendored tokenizer files read from upstream
//! `sgl-router/src/config/types.rs` (without the clap derive).

/// Encode backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TokenizerBackend {
    /// Hugging Face `tokenizers`.
    #[default]
    Hf,
    /// `fastokens` BPE encoding with Hugging Face decoding.
    Fast,
}

/// Router tokenizer encode settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenizerConfig {
    pub backend: TokenizerBackend,
    /// L1 prefix-tokenization cache budget in MiB; 0 disables the cache.
    pub l1_cache_mb: usize,
}
