//! DeepSeek-V4/V4.1 (and other verified) chat rendering + prompt ids for `input_ids`
//! forwarding, vendored from sglang `sgl-router/src/tokenizer` at 60d23a1ef6:
//! `adapter.rs`, `chat_formatter.rs`, `kimi.rs`, `stats.rs` unchanged except that
//! their test modules are dropped (upstream runs them). This file holds the items
//! of upstream `tokenizer/mod.rs` they use.

pub mod adapter;
pub mod chat_formatter;
mod kimi;
pub mod stats;

/// Which chats may carry router-rendered `input_ids`, by how well the model's
/// renderer is verified against SGLang.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardingScope {
    Never,
    /// Only request shapes the per-shape guard allows.
    Guarded,
    /// Every non-multimodal chat.
    AllText,
}

pub(crate) const MEDIA_TOKENS: &[&str] = &["<｜deepseek_image｜>", "<|image|>"];

/// Ids that follow each image placeholder in a chat's routing ids (see
/// [`tag_images`]): [`MEDIA_TAG_MARK`], then two from the image's identity.
pub const MEDIA_TAG_LEN: usize = 3;

/// The id that opens an image's identity tag. No tokenizer vocabulary reaches
/// it, so it marks ids that `tag_images` produced: a placeholder a caller's
/// `input_ids` or a `/generate` prompt spells out is not followed by it, and
/// media affinity leaves such prompts alone (see
/// [`crate::state::kv_events::HashTree::first_media_position`]).
pub const MEDIA_TAG_MARK: u32 = u32::MAX;

/// Routing-only ids for a chat with images: after each placeholder in `ids`,
/// [`MEDIA_TAG_LEN`] ids derived from the image's source (`images`, in
/// placeholder order), so chats whose text is the same but whose images differ
/// hash differently from their first image on, as they do in the engine, whose
/// cache keys carry each image's own hash. Nothing before the first image
/// changes, so the prefix KV events can confirm is hashed as the engine hashes
/// it. These ids never reach an engine nor a token count: a chat with media is
/// ineligible for `input_ids` forwarding, and counts use the untagged ids.
pub(crate) fn tag_images(ids: Vec<u32>, placeholders: &[u32], images: &[String]) -> Vec<u32> {
    if placeholders.is_empty() || images.is_empty() {
        return ids;
    }
    let mut tagged = Vec::with_capacity(ids.len() + images.len() * MEDIA_TAG_LEN);
    let mut images = images.iter();
    for id in ids {
        tagged.push(id);
        if placeholders.contains(&id) {
            if let Some(source) = images.next() {
                tagged.extend(media_tag(source));
            }
        }
    }
    tagged
}

/// An image's identity tag: [`MEDIA_TAG_MARK`], then the leading bytes of its
/// source's SHA-256, as a URL or data URL is the identity the engine's own
/// image hash follows.
fn media_tag(source: &str) -> [u32; MEDIA_TAG_LEN] {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(source.as_bytes());
    let mut tag = [MEDIA_TAG_MARK; MEDIA_TAG_LEN];
    for (i, word) in tag[1..].iter_mut().enumerate() {
        *word = u32::from_be_bytes(digest[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
    }
    tag
}


