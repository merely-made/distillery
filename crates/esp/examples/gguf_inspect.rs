// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Print a GGUF file's metadata and tensor table.
use esp::infer::gguf::{Gguf, Value};
use std::collections::BTreeMap;

fn show(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let head: Vec<String> = items.iter().take(3).map(show).collect();
            format!("[{} items: {} ...]", items.len(), head.join(", "))
        }
        Value::String(text) if text.len() > 96 => {
            format!("{:?}... ({} bytes)", text.chars().take(96).collect::<String>(), text.len())
        }
        other => format!("{other:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: gguf_inspect FILE [TENSORS]")?;
    let gguf = Gguf::open(std::io::BufReader::new(std::fs::File::open(path)?))?;
    println!("version {}", gguf.version());
    for (key, value) in gguf.metadata() {
        println!("{key} = {}", show(value));
    }
    let mut kinds = BTreeMap::new();
    for info in gguf.tensors().values() {
        let entry = kinds.entry(info.kind.name()).or_insert((0u64, 0u64));
        entry.0 += 1;
        entry.1 += info.bytes;
    }
    println!("{} tensors: {kinds:?}", gguf.tensors().len());
    if std::env::args().nth(2).is_some() {
        for (name, info) in gguf.tensors() {
            println!("{name} {:?} {}", info.dims, info.kind.name());
        }
    }
    Ok(())
}
