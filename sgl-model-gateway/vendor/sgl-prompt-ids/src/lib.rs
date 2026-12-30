//! Prompt ids for a chat request, rendered and encoded as the SGLang engine does,
//! so a router can send them as `input_ids` and the engine skips its own
//! render + tokenize. The rendering and tokenizer code is vendored from sglang
//! `sgl-router` at 60d23a1ef6 (see `tokenizer/mod.rs`); `PromptEncoder` is the
//! small API the gateway uses.

pub mod config;
pub mod tokenizer;

use anyhow::{Context, Result};
use config::{TokenizerBackend, TokenizerConfig};
use serde_json::Value;
use std::sync::Arc;
use tokenizer::adapter::{self, ModelFiles};
use tokenizer::chat_formatter::ChatFormatter;
use tokenizer::stats::TokenizerStats;
use tokenizer::ForwardingScope;

pub struct PromptEncoder {
    cached: Encoder,
    /// Encodes without the L1 cache; None when the L1 cache is off.
    uncached: Option<Encoder>,
    stats: Arc<TokenizerStats>,
}

struct Encoder {
    formatter: ChatFormatter,
    tokenizer: Arc<dynamo_tokenizers::Tokenizer>,
}

impl Encoder {
    fn load(dir: &str, model_id: &str, backend: TokenizerBackend, l1_cache_mb: usize) -> Result<(Self, Arc<TokenizerStats>)> {
        let path = format!("{dir}/tokenizer.json");
        let files = ModelFiles::open(&path);
        let (tokenizer, stats) = adapter::load_with(&path, TokenizerConfig { backend, l1_cache_mb })?;
        let formatter = ChatFormatter::load_from(model_id, &files)?
            .context("the model has no chat renderer")?
            .with_router_tokenizer(&tokenizer);
        anyhow::ensure!(
            formatter.forwarding_scope() == ForwardingScope::AllText,
            "the model's chat renderer is not verified against SGLang"
        );
        Ok((Self { formatter, tokenizer }, stats))
    }
}

impl PromptEncoder {
    /// Load the model's chat renderer from `dir` (`tokenizer.json`,
    /// `tokenizer_config.json`, `config.json`). Errors unless the renderer is
    /// verified against SGLang for every text chat (`ForwardingScope::AllText`).
    pub fn load(dir: &str, model_id: &str, fast: bool, l1_cache_mb: usize) -> Result<Self> {
        let backend = if fast { TokenizerBackend::Fast } else { TokenizerBackend::Hf };
        let (cached, stats) = Encoder::load(dir, model_id, backend, l1_cache_mb)?;
        let uncached = match l1_cache_mb {
            0 => None,
            _ => Some(Encoder::load(dir, model_id, backend, 0)?.0),
        };
        Ok(Self { cached, uncached, stats })
    }

    /// The prompt ids of an OpenAI chat request body, as the engine would encode it.
    /// With `cacheable` false the request neither reads nor fills the L1 cache.
    pub fn encode(&self, request: &Value, cacheable: bool) -> Result<Vec<u32>> {
        let encoder = match (&self.uncached, cacheable) {
            (Some(uncached), false) => uncached,
            _ => &self.cached,
        };
        encoder.formatter.encode(&encoder.tokenizer, request)
    }

    /// Tokens served from and inserted into the L1 prefix cache so far.
    pub fn l1_tokens(&self) -> (u64, u64) {
        self.stats.l1_tokens()
    }
}

impl std::fmt::Debug for PromptEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptEncoder").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a model directory in SGL_PROMPT_IDS_TEST_DIR (model id in
    /// SGL_PROMPT_IDS_TEST_MODEL, default the directory); skipped otherwise.
    #[test]
    fn uncached_encode_matches_and_leaves_the_l1_cache_alone() {
        let Ok(dir) = std::env::var("SGL_PROMPT_IDS_TEST_DIR") else {
            return;
        };
        let model = std::env::var("SGL_PROMPT_IDS_TEST_MODEL").unwrap_or_else(|_| dir.clone());
        let encoder = PromptEncoder::load(&dir, &model, true, 64).unwrap();
        let request = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "a shared prefix of some length ".repeat(40)}]
        });
        let before = encoder.l1_tokens();
        let uncached = encoder.encode(&request, false).unwrap();
        assert_eq!(encoder.l1_tokens(), before);
        let cached = encoder.encode(&request, true).unwrap();
        assert_eq!(uncached, cached);
        assert_ne!(encoder.l1_tokens(), before);
    }
}
