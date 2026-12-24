#[path = "audio/compare.rs"]
mod compare;
#[path = "audio/pinned.rs"]
mod pinned;
#[path = "transcription/reference.rs"]
mod reference;

use anyhow::Result;
use burn::tensor::{DType, Tensor, TensorData};
use compare::{error, values};
use esp::audio::transcription::{
    Config, Device, Encoder, FrontEnd, LoadError, ModelFile, MonoBuffer, Options, Parakeet,
    TranscribeError, Transducer, Vocabulary, Weights,
};
use esp::audio::weights::Source;
use reference::{emissions, fixture, tiny_model, tiny_vocabulary};
use safetensors::SafeTensors;

const LIMIT: f64 = 1e-5;
const FEATURE_LIMIT: f64 = 1e-4;

#[test]
fn features_match_transformers() -> Result<()> {
    let bytes = std::fs::read(fixture("reference.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (waveform, _) = values(&dump, "waveform")?;
    let (expected, _) = values(&dump, "features")?;
    let error = error(&FrontEnd::new(24).features(&waveform), &expected);
    println!("features: {error:.2e}");
    assert!(error < FEATURE_LIMIT, "{error:e}");
    Ok(())
}

#[test]
fn every_layer_matches_transformers() -> Result<()> {
    let device = Device::flex();
    let config = Config::open(fixture("config.json"))?;
    let weights = Weights::open(fixture("tiny.safetensors"))?;
    let source = Source {
        weights: &weights,
        device: &device,
        dtype: DType::F32,
    };
    let bytes = std::fs::read(fixture("reference.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;

    let (features, shape) = values(&dump, "features")?;
    let features =
        Tensor::<3>::from_data(TensorData::new(features, [1, shape[0], shape[1]]), &device);
    let mut layers = Vec::new();
    Encoder::load(&source, &config)?.forward_traced(features, &mut |name, tensor| {
        layers.push((name.to_owned(), compare::floats(tensor.clone())));
    });
    assert_eq!(layers.len(), 2 + config.layers);

    let (projected, shape) = values(&dump, "projected")?;
    let projected =
        Tensor::<2>::from_data(TensorData::new(projected, [shape[1], shape[2]]), &device);
    let (tokens, _) = values(&dump, "tokens")?;
    let tokens: Vec<usize> = tokens.iter().map(|token| *token as usize).collect();
    let transducer = Transducer::load(&source, &config)?;
    layers.push(("lattice".into(), transducer.lattice(projected, &tokens)));

    for (name, got) in &layers {
        let error = error(got, &values(&dump, name)?.0);
        println!("{name:>12}: {error:.2e}");
        assert!(error < LIMIT, "{name}: {error:e}");
    }
    Ok(())
}

#[test]
fn a_buffer_decodes_to_the_reference_emissions() -> Result<()> {
    let bytes = std::fs::read(fixture("reference.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (waveform, _) = values(&dump, "waveform")?;
    let audio = MonoBuffer::new(16_000, waveform);
    let model = tiny_model()?;
    for (name, max_symbols_per_frame) in [("emissions", 10), ("capped", 2)] {
        let options = Options {
            max_symbols_per_frame,
            ..Options::default()
        };
        let got = model.emissions(&audio, &options, &|_| {}, &|| false)?;
        assert_eq!(got, emissions(&dump, name)?, "{name}");
        assert!(got.len() > 20);
    }
    Ok(())
}

#[test]
fn words_are_in_order_and_inside_the_audio() -> Result<()> {
    let model = tiny_model()?;
    let audio = MonoBuffer::new(16_000, reference::sweep(56_123));
    for window_seconds in [1.0, 1.5, 60.0] {
        let options = Options {
            window_seconds,
            ..Options::default()
        };
        let done = std::cell::RefCell::new(Vec::new());
        let transcript = model.transcribe(
            &audio,
            &options,
            &|part| done.borrow_mut().push(part),
            &|| false,
        )?;
        assert!(!transcript.words.is_empty(), "{window_seconds}");
        assert!(done.borrow().is_sorted() && done.borrow().last() == Some(&1.0));
        assert_eq!(done.borrow().len() > 1, window_seconds < 4.0);
        let mut limit = 0.0;
        for word in &transcript.words {
            assert!(word.start >= limit && word.end >= word.start, "{word:?}");
            limit = word.end;
        }
        assert!(limit <= audio.duration_secs());
    }
    Ok(())
}

#[test]
fn unusable_requests_are_refused() -> Result<()> {
    let model = tiny_model()?;
    let run = |rate, options: &Options, cancel: &dyn Fn() -> bool| {
        let audio = MonoBuffer::new(rate, vec![0.1; 40_000]);
        model.transcribe(&audio, options, &|_| {}, cancel).err()
    };
    let usual = Options::default();
    assert_eq!(
        run(44_100, &usual, &|| false),
        Some(TranscribeError::SampleRate {
            expected: 16_000,
            got: 44_100
        })
    );
    let short = Options {
        window_seconds: 0.5,
        ..usual
    };
    assert_eq!(
        run(16_000, &short, &|| false),
        Some(TranscribeError::Window(0.5))
    );
    let silent = Options {
        max_symbols_per_frame: 0,
        ..usual
    };
    assert_eq!(
        run(16_000, &silent, &|| false),
        Some(TranscribeError::MaxSymbols)
    );
    assert_eq!(
        run(16_000, &usual, &|| true),
        Some(TranscribeError::Cancelled)
    );

    let empty = MonoBuffer::new(16_000, Vec::new());
    let transcript = model.transcribe(&empty, &usual, &|_| {}, &|| false)?;
    assert!(transcript.words.is_empty() && transcript.text.is_empty());
    Ok(())
}

#[test]
fn files_that_do_not_belong_together_are_refused() -> Result<()> {
    let device = Device::flex();
    let weights = Weights::open(fixture("tiny.safetensors"))?;
    let config = Config::open(fixture("config.json"))?;
    let short = Vocabulary::new(vec!["a".into()]);
    assert!(matches!(
        Parakeet::load(&weights, config.clone(), short, &device),
        Err(LoadError::Vocabulary {
            pieces: 1,
            tokens: 10
        })
    ));
    let wide = Config {
        intermediate: 64,
        ..config
    };
    assert!(matches!(
        Parakeet::load(&weights, wide, tiny_vocabulary(), &device),
        Err(LoadError::Weights(_))
    ));
    let path = fixture("tiny.safetensors");
    let files = [ModelFile {
        role: "weights",
        path: &path,
    }];
    assert!(matches!(
        Parakeet::open(&files, &device),
        Err(LoadError::MissingFile { role: "config" })
    ));
    Ok(())
}

const REAL_LIMIT: f64 = 1e-4;

#[cfg(feature = "audio-transcription-wgpu")]
fn real_device() -> Device {
    Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
}

#[cfg(not(feature = "audio-transcription-wgpu"))]
fn real_device() -> Device {
    Device::flex()
}

fn real_run(id: &str, clips_end: &str) -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("ESP_PARAKEET_DIR")?);
    let row = pinned::manifest_row(id)?;
    pinned::assert_pinned(&row, &dir)?;
    let paths: Vec<_> = row["artifacts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| Some((entry["role"].as_str()?, dir.join(entry["file"].as_str()?))))
        .collect();
    let files: Vec<_> = paths
        .iter()
        .map(|(role, path)| ModelFile { role, path })
        .collect();
    let device = real_device();
    let model = Parakeet::open(&files, &device)?;
    assert_eq!(
        Some(u64::from(model.sample_rate())),
        row["sample_rate"].as_u64()
    );

    let mut clips = 0;
    for entry in std::fs::read_dir(&dir)? {
        let path = entry?.path();
        if !path.to_string_lossy().ends_with(clips_end) {
            continue;
        }
        clips += 1;
        println!("{} on {device:?}", path.display());
        reference::compare_clip(&model, &path, REAL_LIMIT)?;
    }
    assert!(clips > 0, "no reference clip in {}", dir.display());
    Ok(())
}

#[test]
#[ignore = "needs the f32 checkpoint and reference clips in ESP_PARAKEET_DIR"]
fn real_model_matches_transformers() -> Result<()> {
    real_run("parakeet-tdt-0.6b-v3", ".f32.safetensors")
}

#[test]
#[ignore = "needs the q8_0 checkpoint and reference clips in ESP_PARAKEET_DIR"]
fn quantized_model_matches_transformers() -> Result<()> {
    real_run("parakeet-tdt-0.6b-v3-q8", ".q8.safetensors")
}
