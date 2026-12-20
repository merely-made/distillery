fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [source, directory] = args.as_slice() else {
        return Err("usage: gguf_convert FILE.gguf MODEL_DIR".into());
    };
    esp::infer::gguf::convert_to_directory(source.as_ref(), directory.as_ref(), 8 << 30)?;
    Ok(())
}
