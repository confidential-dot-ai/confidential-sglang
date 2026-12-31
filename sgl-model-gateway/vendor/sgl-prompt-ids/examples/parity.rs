//! dsv41 parity over the vendored crate: `parity <dir> <requests.jsonl> <out.jsonl>`.
use serde_json::{json, Value};
use std::io::{BufRead, Write};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let enc = sgl_prompt_ids::PromptEncoder::load(&a[1], "deepseek-ai/DeepSeek-V4.1-Flash-1214", true, 1024).unwrap();
    let mut out = std::fs::File::create(&a[3]).unwrap();
    for line in std::io::BufReader::new(std::fs::File::open(&a[2]).unwrap()).lines() {
        let case: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let t = std::time::Instant::now();
        let row = match enc.encode(&case["request"], true) {
            Ok(ids) => json!({"id": case["id"], "ids": ids, "ms": t.elapsed().as_secs_f64() * 1e3}),
            Err(e) => json!({"id": case["id"], "error": format!("{e:#}")}),
        };
        writeln!(out, "{row}").unwrap();
    }
    eprintln!("l1 {:?}", enc.l1_tokens());
}
