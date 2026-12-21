#[path = "../../src/resources/lexical_codec.rs"]
mod lexical_codec;

use lexical_codec::{LexicalBatch, run_canonical};

fn fixture() -> Vec<u8> {
    LexicalBatch::new(
        64,
        vec![
            "async rust programming".to_string(),
            "rust runtime internals".to_string(),
            "italian dinner recipes".to_string(),
        ],
    )
    .encode()
}

#[unsafe(no_mangle)]
pub extern "C" fn canonical_len() -> u32 {
    run_canonical(&fixture()).expect("fixture embeds").len() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn receipt_digest() -> *const u8 {
    let canonical = run_canonical(&fixture()).expect("fixture embeds");
    let digest = blake3::hash(&canonical).as_bytes().to_vec();
    Box::leak(digest.into_boxed_slice()).as_ptr()
}
