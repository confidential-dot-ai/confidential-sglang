//! Declared media limits, enforced at the router.
//!
//! A supplier may decline a modality, which exempts it from inspection. The
//! declaration is only worth anything if the endpoint actually refuses it:
//! otherwise a video request is forwarded to a worker that will attempt to
//! decode it, and the traffic we said we do not take is served anyway.
//!
//! For chat completions and Messages. `openai-protocol` 1.0.0 deserializes every
//! non-text `/v1/responses` part into a unit `Unknown`, so the router can
//! neither see nor forward images or video on that endpoint.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use openai_protocol::{
    chat::{ChatMessage, MessageContent},
    common::ContentPart,
    messages::{
        ImageSource, InputContent, InputContentBlock, InputMessage, ToolResultContent,
        ToolResultContentBlock,
    },
};

/// Content parts of a chat message; empty when the content is a bare string.
fn message_parts(message: &ChatMessage) -> &[ContentPart] {
    let content = match message {
        ChatMessage::System { content, .. }
        | ChatMessage::User { content, .. }
        | ChatMessage::Tool { content, .. }
        | ChatMessage::Developer { content, .. } => Some(content),
        ChatMessage::Assistant { content, .. } => content.as_ref(),
        // Text-only by construction; no parts to inspect.
        ChatMessage::Function { .. } => None,
    };
    match content {
        Some(MessageContent::Parts(parts)) => parts,
        _ => &[],
    }
}

/// Index of the first message carrying a video part, if any.
///
/// Reported as `messages[i]` so a caller can find the offending part rather
/// than bisecting a long conversation.
pub fn first_video_message(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().position(|message| {
        message_parts(message)
            .iter()
            .any(|part| matches!(part, ContentPart::VideoUrl { .. }))
    })
}

/// Number of image parts across all messages.
///
/// A count rather than a position: the image ceiling is spent per image, so a
/// request carrying three images takes three slots. Every turn counts,
/// assistant ones included: the worker handles an image wherever it sits in
/// the conversation.
pub fn count_image_parts(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .flat_map(message_parts)
        .filter(|part| matches!(part, ContentPart::ImageUrl { .. }))
        .count()
}

// ---------------------------------------------------------------------------
// Image area, for the megapixel admission ceiling.
//
// Counting images is not enough to protect base-GPU memory: 200 thumbnails and
// 200 full-resolution photographs are the same count and ~14x apart in
// preprocessing cost. Measured on the B300 deployment this policy came from
// (not DeepSeek-V4.1), ~1000 MP in flight was clean and
// ~1250 MP exhausted the base GPU, so the ceiling is expressed in pixels.
//
// Dimensions come from the file header, not a decode: every format below states
// width and height in its first bytes, so a base64 payload is measured by
// decoding a short prefix rather than the image.
// ---------------------------------------------------------------------------

/// Decoded bytes inspected when looking for image dimensions.
///
/// Bounded on purpose: a crafted payload must not make admission expensive.
/// A JPEG whose SOF sits behind a large EXIF block gets one larger retry.
const HEADER_PROBE_BYTES: usize = 512;
const JPEG_PROBE_BYTES: usize = 96 * 1024;

/// Area charged to an image whose dimensions cannot be read.
///
/// Remote URLs are the case that matters: the router does not fetch them, so
/// their size is unknowable at admission. The default is the spec's own
/// `max_total_pixels` ceiling -- the largest area an image is allowed to
/// contribute -- because the failure this guards against is a wedged node,
/// and a refused request is recoverable where an exhausted base GPU is not.
///
/// Tunable (`--unmeasured-image-megapixels`) rather than fixed: if real traffic
/// turns out to be URL-heavy, charging every URL the maximum would shed
/// legitimate requests, and that is a one-flag correction rather than a build.
/// Watch `smg_image_rejected_total` split by reason before lowering it.
pub const UNMEASURED_IMAGE_PIXELS: u64 = 12_845_056;

/// The base64 payload of a `data:` URL, if this is one.
fn data_url_payload(url: &str) -> Option<&str> {
    const MARKER: &str = ";base64,";
    let rest = url.strip_prefix("data:")?;
    let at = rest.find(MARKER)?;
    Some(&rest[at + MARKER.len()..])
}

/// Decode at most `max_bytes` of a base64 payload.
///
/// Takes whole quads so the decoder never sees a partial group; a payload that
/// is not clean base64 yields `None` and is charged the default.
fn decode_prefix(payload: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let quads = max_bytes.div_ceil(3) * 4;
    let take = quads.min(payload.len()) / 4 * 4;
    STANDARD.decode(payload.as_bytes().get(..take)?).ok()
}

fn png_dimensions(b: &[u8]) -> Option<(u64, u64)> {
    if b.len() < 24 || &b[..8] != b"\x89PNG\r\n\x1a\n" || &b[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes(b[16..20].try_into().ok()?);
    let h = u32::from_be_bytes(b[20..24].try_into().ok()?);
    Some((u64::from(w), u64::from(h)))
}

fn gif_dimensions(b: &[u8]) -> Option<(u64, u64)> {
    if b.len() < 10 || (&b[..6] != b"GIF87a" && &b[..6] != b"GIF89a") {
        return None;
    }
    let w = u16::from_le_bytes(b[6..8].try_into().ok()?);
    let h = u16::from_le_bytes(b[8..10].try_into().ok()?);
    Some((u64::from(w), u64::from(h)))
}

/// WebP in its three container flavours: extended, lossless, lossy.
fn webp_dimensions(b: &[u8]) -> Option<(u64, u64)> {
    if b.len() < 30 || &b[..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return None;
    }
    match &b[12..16] {
        // VP8X: 24-bit canvas width-1 / height-1, little endian.
        b"VP8X" => {
            let w = u32::from(b[24]) | u32::from(b[25]) << 8 | u32::from(b[26]) << 16;
            let h = u32::from(b[27]) | u32::from(b[28]) << 8 | u32::from(b[29]) << 16;
            Some((u64::from(w) + 1, u64::from(h) + 1))
        }
        // VP8L: 14 bits each, packed behind a 0x2f signature byte.
        b"VP8L" => {
            if b[20] != 0x2f {
                return None;
            }
            let bits = u32::from_le_bytes(b[21..25].try_into().ok()?);
            Some((
                u64::from(bits & 0x3FFF) + 1,
                u64::from(bits >> 14 & 0x3FFF) + 1,
            ))
        }
        // VP8 : key-frame header after the 0x9d 0x01 0x2a sync code.
        b"VP8 " => {
            if b[23..26] != [0x9d, 0x01, 0x2a] {
                return None;
            }
            let w = u16::from_le_bytes(b[26..28].try_into().ok()?) & 0x3FFF;
            let h = u16::from_le_bytes(b[28..30].try_into().ok()?) & 0x3FFF;
            Some((u64::from(w), u64::from(h)))
        }
        _ => None,
    }
}

/// Walk JPEG segments to the start-of-frame, which states the dimensions.
///
/// The marker is not at a fixed offset: APP segments (EXIF above all) sit in
/// front of it and can be tens of kilobytes long, so the header has to be
/// walked rather than indexed.
fn jpeg_dimensions(b: &[u8]) -> Option<(u64, u64)> {
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 9 < b.len() {
        if b[i] != 0xFF || b[i + 1] == 0xFF {
            i += 1; // fill byte or desync
            continue;
        }
        let marker = b[i + 1];
        // Standalone markers carry no length field.
        if marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            i += 2;
            continue;
        }
        // SOF0-3, 5-7, 9-11, 13-15. C4/C8/CC are tables, not frames.
        if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let h = u16::from_be_bytes(b[i + 5..i + 7].try_into().ok()?);
            let w = u16::from_be_bytes(b[i + 7..i + 9].try_into().ok()?);
            return Some((u64::from(w), u64::from(h)));
        }
        let length = usize::from(u16::from_be_bytes(b[i + 2..i + 4].try_into().ok()?));
        if length < 2 {
            return None;
        }
        i += 2 + length;
    }
    None
}

fn sniff_dimensions(b: &[u8]) -> Option<(u64, u64)> {
    png_dimensions(b)
        .or_else(|| gif_dimensions(b))
        .or_else(|| webp_dimensions(b))
        .or_else(|| jpeg_dimensions(b))
}

/// Pixel area of one image reference.
///
/// Anything unreadable -- a remote URL, an unknown container, a truncated or
/// corrupt payload -- is charged `UNMEASURED_IMAGE_PIXELS`. Erring high is the
/// safe direction: an under-charged image is one that can still exhaust the GPU.
pub fn image_url_pixels(url: &str, unmeasured: u64) -> u64 {
    let Some(payload) = data_url_payload(url) else {
        return unmeasured;
    };
    base64_image_pixels(payload, unmeasured)
}

fn base64_image_pixels(payload: &str, unmeasured: u64) -> u64 {
    if let Some(head) = decode_prefix(payload, HEADER_PROBE_BYTES) {
        if let Some((w, h)) = sniff_dimensions(&head) {
            return w.saturating_mul(h);
        }
        // A JPEG hiding its SOF behind EXIF: one bounded second look.
        if head.len() >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
            if let Some(more) = decode_prefix(payload, JPEG_PROBE_BYTES) {
                if let Some((w, h)) = jpeg_dimensions(&more) {
                    return w.saturating_mul(h);
                }
            }
        }
    }
    unmeasured
}

/// Total image area across all messages, in pixels.
pub fn sum_image_pixels(messages: &[ChatMessage], unmeasured: u64) -> u64 {
    messages
        .iter()
        .flat_map(message_parts)
        .filter_map(|part| match part {
            ContentPart::ImageUrl { image_url } => {
                Some(image_url_pixels(&image_url.url, unmeasured))
            }
            _ => None,
        })
        .fold(0u64, u64::saturating_add)
}

/// Count Messages API image inputs and their total area, including images in tool results.
pub fn messages_image_usage(messages: &[InputMessage], unmeasured: u64) -> (usize, u64) {
    let mut count = 0;
    let mut pixels = 0u64;
    let mut add_image = |source: &ImageSource| {
        count += 1;
        let area = match source {
            ImageSource::Base64 { data, .. } => base64_image_pixels(data, unmeasured),
            ImageSource::Url { url } => image_url_pixels(url, unmeasured),
        };
        pixels = pixels.saturating_add(area);
    };
    for message in messages {
        if let InputContent::Blocks(blocks) = &message.content {
            for block in blocks {
                match block {
                    InputContentBlock::Image(image) => add_image(&image.source),
                    InputContentBlock::ToolResult(result) => {
                        if let Some(ToolResultContent::Blocks(blocks)) = &result.content {
                            for block in blocks {
                                if let ToolResultContentBlock::Image(image) = block {
                                    add_image(&image.source);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (count, pixels)
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{ImageUrl, VideoUrl};

    use super::*;

    fn user_with(parts: Vec<ContentPart>) -> ChatMessage {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            name: None,
        }
    }

    fn text_user(text: &str) -> ChatMessage {
        ChatMessage::User {
            content: MessageContent::Text(text.to_string()),
            name: None,
        }
    }

    fn image_part(url: &str) -> ContentPart {
        ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: url.into(),
                detail: None,
            },
        }
    }

    fn video_part(url: &str) -> ContentPart {
        ContentPart::VideoUrl {
            video_url: VideoUrl { url: url.into() },
        }
    }

    #[test]
    fn video_is_found_behind_a_leading_image() {
        let messages = vec![
            text_user("first"),
            user_with(vec![
                image_part("https://example.invalid/a.png"),
                video_part("https://example.invalid/a.mp4"),
            ]),
        ];
        assert_eq!(first_video_message(&messages), Some(1));
        assert_eq!(
            first_video_message(&[user_with(vec![image_part("https://example.invalid/a.png")])]),
            None
        );
    }

    #[test]
    fn video_in_an_assistant_turn_still_counts() {
        let message = ChatMessage::Assistant {
            content: Some(MessageContent::Parts(vec![video_part(
                "https://example.invalid/a.mp4",
            )])),
            name: None,
            tool_calls: None,
            reasoning_content: None,
        };
        assert_eq!(first_video_message(&[message]), Some(0));
    }

    #[test]
    fn images_are_counted_in_every_turn_but_video_is_not() {
        let messages = vec![
            ChatMessage::System {
                content: MessageContent::Text("be brief".into()),
                name: None,
            },
            user_with(vec![
                image_part("https://example.invalid/a.png"),
                image_part("https://example.invalid/b.png"),
                video_part("https://example.invalid/a.mp4"),
            ]),
            ChatMessage::Assistant {
                content: Some(MessageContent::Parts(vec![image_part(
                    "https://example.invalid/c.png",
                )])),
                name: None,
                tool_calls: None,
                reasoning_content: None,
            },
            ChatMessage::Assistant {
                content: None,
                name: None,
                tool_calls: None,
                reasoning_content: None,
            },
        ];
        assert_eq!(count_image_parts(&messages), 3);
    }

    fn data_url(bytes: &[u8], mime: &str) -> String {
        format!("data:{mime};base64,{}", STANDARD.encode(bytes))
    }

    /// An area is read from the header alone; anything that cannot be read,
    /// a remote URL above all, is charged the unmeasured default.
    #[test]
    fn image_area_comes_from_the_header_or_the_default() {
        let mut png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        png.extend_from_slice(&1920u32.to_be_bytes());
        png.extend_from_slice(&1080u32.to_be_bytes());
        png.extend_from_slice(&[8, 2, 0, 0, 0]);
        assert_eq!(
            image_url_pixels(&data_url(&png, "image/png"), 7),
            1920 * 1080
        );

        // A JPEG with its start-of-frame behind an APP1 segment.
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x10];
        jpeg.extend_from_slice(&[0u8; 14]);
        jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        jpeg.extend_from_slice(&480u16.to_be_bytes());
        jpeg.extend_from_slice(&640u16.to_be_bytes());
        jpeg.extend_from_slice(&[0u8; 8]);
        assert_eq!(
            image_url_pixels(&data_url(&jpeg, "image/jpeg"), 7),
            640 * 480
        );

        assert_eq!(image_url_pixels("https://example.invalid/a.png", 7), 7);
        assert_eq!(
            image_url_pixels(&data_url(b"not an image", "image/png"), 7),
            7
        );

        let messages = vec![user_with(vec![
            image_part(&data_url(&png, "image/png")),
            image_part("https://example.invalid/b.png"),
        ])];
        assert_eq!(sum_image_pixels(&messages, 7), 1920 * 1080 + 7);

        let messages: Vec<InputMessage> = serde_json::from_value(serde_json::json!([{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": STANDARD.encode(&png)
                }},
                {"type": "tool_result", "tool_use_id": "tool_1", "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.invalid/b.png"}}
                ]}
            ]
        }])).unwrap();
        assert_eq!(messages_image_usage(&messages, 7), (2, 1920 * 1080 + 7));
    }
}
