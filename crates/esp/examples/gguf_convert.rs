// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Convert a GGUF model into a model directory the importer reads.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, directory] = args.as_slice() else {
        return Err("usage: gguf_convert FILE.gguf MODEL_DIR".into());
    };
    // No single tensor of a model this reader converts exceeds 8 GiB stored.
    esp::infer::gguf::convert_to_directory(source.as_ref(), directory.as_ref(), 8 << 30)?;
    Ok(())
}
