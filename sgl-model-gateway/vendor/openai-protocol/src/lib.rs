// Protocol definitions and validation for various LLM APIs
// This module provides a structured approach to handling different API protocols

/// Default model identifier used when no model is specified.
///
/// This constant should be used instead of hardcoded "unknown" strings
/// throughout the codebase for consistency.
pub const UNKNOWN_MODEL_ID: &str = "unknown";

pub mod builders;
pub mod chat;
pub mod classify;
pub mod common;
pub mod completion;
pub mod embedding;
pub mod event_types;
pub mod generate;
pub mod messages;
pub mod parser;
pub mod rerank;
pub mod responses;
pub mod sampling_params;
pub mod tokenize;
pub mod validated;
pub mod worker_spec;

#[cfg(test)]
mod cache_salt_tests {
    use serde::{de::DeserializeOwned, Serialize};
    use serde_json::{json, Value};

    use crate::{
        chat::ChatCompletionRequest, messages::CreateMessageRequest, responses::ResponsesRequest,
    };

    fn assert_cache_salt_round_trip<T: DeserializeOwned + Serialize>(mut body: Value) {
        let request: T = serde_json::from_value(body.clone()).unwrap();
        assert!(serde_json::to_value(request)
            .unwrap()
            .get("cache_salt")
            .is_none());

        for salt in ["", "  Tenant/雪\n  "] {
            body["cache_salt"] = json!(salt);
            let request: T = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(serde_json::to_value(request).unwrap()["cache_salt"], salt);
        }
    }

    #[test]
    fn chat_cache_salt() {
        assert_cache_salt_round_trip::<ChatCompletionRequest>(json!({
            "model": "model", "messages": [{"role": "user", "content": "Hello"}]
        }));
    }

    #[test]
    fn responses_cache_salt() {
        assert_cache_salt_round_trip::<ResponsesRequest>(json!({
            "model": "model", "input": "Hello"
        }));
    }

    #[test]
    fn messages_cache_salt() {
        assert_cache_salt_round_trip::<CreateMessageRequest>(json!({
            "model": "model", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8
        }));
    }
}
