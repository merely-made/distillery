use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use esp::audio::transcription::{
    Config, Device, Emission, MonoBuffer, Options, Parakeet, Vocabulary, Weights,
};
use safetensors::SafeTensors;

use super::compare::{error, floats, values};

pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/parakeet")
        .join(name)
}

pub fn tiny_vocabulary() -> Vocabulary {
    let pieces = [
        "<unk>", "▁the", "▁mo", "on", ".", "▁why", "▁we", "▁go", "s", "t",
    ];
    Vocabulary::new(pieces.map(String::from).to_vec())
}

pub fn tiny_model() -> Result<Parakeet> {
    Ok(Parakeet::load(
        &Weights::open(fixture("tiny.safetensors"))?,
        Config::open(fixture("config.json"))?,
        tiny_vocabulary(),
        &Device::flex(),
    )?)
}

pub fn emissions(dump: &SafeTensors, name: &str) -> Result<Vec<Emission>> {
    let (rows, _) = values(dump, name)?;
    Ok(rows
        .as_chunks::<3>()
        .0
        .iter()
        .map(|[token, frame, duration]| Emission {
            token: *token as usize,
            frame: *frame as usize,
            duration: *duration as usize,
        })
        .collect())
}

pub fn sweep(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.3 * (std::f32::consts::TAU * (200.0 + 300.0 * t) * t).sin()
        })
        .collect()
}

pub fn compare_clip(model: &Parakeet, path: &Path, limit: f64) -> Result<()> {
    let bytes = std::fs::read(path)?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (_, header) = SafeTensors::read_metadata(&bytes)?;
    let text = header
        .metadata()
        .as_ref()
        .and_then(|metadata| metadata.get("text"))
        .context("the reference has no text")?;
    let (waveform, _) = values(&dump, "waveform")?;
    let (features, _) = values(&dump, "features")?;
    let from_audio = error(&model.front_end().features(&waveform), &features);
    println!("   features: {from_audio:.2e}");
    assert!(from_audio < limit, "features: {from_audio:e}");
    let mut over = Vec::new();
    let mut worst = 0.0f64;
    let mut failed = None;
    model.encode(features, &mut |name, tensor| {
        let expected = match values(&dump, name) {
            Ok((expected, _)) => expected,
            Err(missing) => {
                failed = Some(missing);
                return;
            },
        };
        let error = error(&floats(tensor.clone()), &expected);
        worst = worst.max(error);
        if error.is_nan() || error > limit {
            over.push((name.to_owned(), error));
        }
    });
    if let Some(missing) = failed {
        return Err(missing);
    }
    println!("worst layer: {worst:.2e}");

    let audio = MonoBuffer::new(16_000, waveform);
    let started = Instant::now();
    let got = model.emissions(&audio, &Options::default(), &|_| {}, &|| false)?;
    println!(
        "{:.1} s of audio in {:.1} s",
        audio.duration_secs(),
        started.elapsed().as_secs_f64()
    );
    let transcript = model.transcript(&got, audio.duration_secs());
    let expected = emissions(&dump, "emissions")?;
    let moved = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
    println!(
        "{moved} of {} emissions differ\n{}",
        expected.len(),
        transcript.text
    );
    for word in transcript.words.iter().take(6) {
        println!("{:6.2} {:6.2} {}", word.start, word.end, word.text);
    }
    assert!(over.is_empty(), "over the limit: {over:?}");
    assert_eq!(got, expected);
    assert_eq!(transcript.text, text.trim());
    assert!(transcript.words.windows(2).all(|w| w[0].end <= w[1].start));
    assert!(
        transcript
            .words
            .iter()
            .all(|w| w.start <= w.end && w.end <= audio.duration_secs())
    );
    Ok(())
}
