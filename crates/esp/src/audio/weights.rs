use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use half::f16;
use pytorch_reader::PytorchReader;
use safetensors::tensor::{Metadata, TensorView};

#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
    #[error("cannot read the checkpoint: {0}")]
    Read(#[from] pytorch_reader::PytorchError),
    #[error("cannot read a tensor: {0}")]
    Io(#[from] std::io::Error),
    #[error("the weights file is damaged: {0}")]
    Format(String),
    #[error("the checkpoint has no tensor {0}")]
    Missing(String),
    #[error("{name} is {got:?}, expected f32 with {expected} dimensions")]
    Shape {
        name: String,
        got: Vec<usize>,
        expected: usize,
    },
}

pub trait TensorSource: Send + Sync {
    fn names(&self) -> Vec<String>;

    fn has(&self, name: &str) -> bool;

    fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), WeightsError>;
}

pub struct Weights {
    reader: Reader,
    prefix: String,
}

enum Reader {
    Checkpoint(PytorchReader),
    SafeTensors {
        file: Mutex<File>,
        start: u64,
        header: Metadata,
    },
    Other(Box<dyn TensorSource>),
}

const _: fn() = || {
    fn both<T: Send + Sync>() {}
    both::<Weights>();
};

impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let path = path.as_ref();
        let reader = if path.extension().is_some_and(|e| e == "safetensors") {
            open_safetensors(path)?
        } else {
            Reader::Checkpoint(PytorchReader::new(path)?)
        };
        Ok(Self {
            reader,
            prefix: String::new(),
        })
    }

    #[must_use]
    pub fn from_source(source: Box<dyn TensorSource>) -> Self {
        Self {
            reader: Reader::Other(source),
            prefix: String::new(),
        }
    }

    #[must_use]
    pub fn with_prefix(mut self, prefix: impl AsRef<str>) -> Self {
        self.prefix.push_str(prefix.as_ref());
        self
    }

    fn key<'a>(&self, name: &'a str) -> Cow<'a, str> {
        if self.prefix.is_empty() {
            Cow::Borrowed(name)
        } else {
            Cow::Owned(format!("{}{name}", self.prefix))
        }
    }

    pub fn has(&self, name: &str) -> bool {
        let key = self.key(name);
        let name = &*key;
        match &self.reader {
            Reader::Checkpoint(reader) => reader.get(name).is_some(),
            Reader::SafeTensors { header, .. } => header.info(name).is_some(),
            Reader::Other(source) => source.has(name),
        }
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        let all: Vec<String> = match &self.reader {
            Reader::Checkpoint(reader) => reader.keys(),
            Reader::SafeTensors { header, .. } => header.tensors().into_keys().collect(),
            Reader::Other(source) => source.names(),
        };
        let mut names: Vec<String> = all
            .iter()
            .filter_map(|name| name.strip_prefix(self.prefix.as_str()))
            .map(str::to_owned)
            .collect();
        names.sort();
        names
    }

    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&str> {
        match &self.reader {
            Reader::SafeTensors { header, .. } => {
                header.metadata().as_ref()?.get(key).map(String::as_str)
            },
            Reader::Checkpoint(_) | Reader::Other(_) => None,
        }
    }

    pub fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), WeightsError> {
        let key = self.key(name);
        let name = &*key;
        let missing = || WeightsError::Missing(name.into());
        let (bytes, shape, half) = match &self.reader {
            Reader::Other(source) => return source.read(name),
            Reader::Checkpoint(reader) => {
                let tensor = reader.get(name).ok_or_else(missing)?;
                if tensor.dtype() != pytorch_reader::DType::F32 {
                    return Err(not_f32(name, tensor.shape()));
                }
                (tensor.read()?, tensor.shape().to_vec(), false)
            }
            Reader::SafeTensors {
                file,
                start,
                header,
            } => {
                let info = header.info(name).ok_or_else(missing)?;
                let half = match info.dtype {
                    safetensors::Dtype::F32 => false,
                    safetensors::Dtype::F16 => true,
                    _ => return Err(not_f32(name, &info.shape)),
                };
                let (from, to) = info.data_offsets;
                let mut bytes = vec![0; to - from];
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                file.seek(SeekFrom::Start(start + from as u64))?;
                file.read_exact(&mut bytes)?;
                (bytes, info.shape.clone(), half)
            }
        };
        let values = if half {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16::from_le_bytes(*b).to_f32())
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        Ok((values, shape))
    }
}

fn not_f32(name: &str, shape: &[usize]) -> WeightsError {
    WeightsError::Shape {
        name: name.into(),
        got: shape.to_vec(),
        expected: shape.len(),
    }
}

fn open_safetensors(path: &Path) -> Result<Reader, WeightsError> {
    let format = |e: &dyn std::fmt::Display| WeightsError::Format(e.to_string());
    let mut file = File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    if length > 100 << 20 {
        return Err(format(&"header too large"));
    }
    let mut json = vec![0; length as usize];
    file.read_exact(&mut json)?;
    let header: Metadata = serde_json::from_slice(&json).map_err(|e| format(&e))?;
    let start = 8 + length;
    let data = header
        .tensors()
        .values()
        .map(|info| info.data_offsets.1)
        .max()
        .unwrap_or(0);
    if file.metadata()?.len() != start + data as u64 {
        return Err(format(&"the file is not as long as its header says"));
    }
    Ok(Reader::SafeTensors {
        file: Mutex::new(file),
        start,
        header,
    })
}

pub fn convert_to_half_with(
    checkpoint: &Path,
    out: &Path,
    stays_f32: impl Fn(&str) -> bool,
) -> Result<(), WeightsError> {
    let weights = Weights::open(checkpoint)?;
    let Reader::Checkpoint(reader) = &weights.reader else {
        return Err(WeightsError::Format("not a PyTorch checkpoint".into()));
    };
    let mut names = reader.keys();
    names.sort();
    let mut tensors = Vec::with_capacity(names.len());
    for name in names {
        let (values, shape) = weights.read(&name)?;
        let (dtype, bytes) = if stays_f32(&name) {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (safetensors::Dtype::F32, bytes)
        } else {
            let bytes = values
                .iter()
                .flat_map(|v| f16::from_f32(*v).to_le_bytes())
                .collect::<Vec<u8>>();
            (safetensors::Dtype::F16, bytes)
        };
        tensors.push((name, dtype, shape, bytes));
    }
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            TensorView::new(*dtype, shape.clone(), bytes).map(|view| (name.as_str(), view))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| WeightsError::Format(e.to_string()))?;
    safetensors::serialize_to_file(views, None::<HashMap<String, String>>, out)
        .map_err(|e| WeightsError::Format(e.to_string()))
}

#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub weights: &'a Weights,
    pub device: &'a Device,
    pub dtype: DType,
}

impl Source<'_> {
    pub fn tensor<const D: usize>(&self, name: &str) -> Result<Tensor<D>, WeightsError> {
        let (values, shape) = self.weights.read(name)?;
        if shape.len() != D {
            return Err(WeightsError::Shape {
                name: name.into(),
                got: shape,
                expected: D,
            });
        }
        let tensor: Tensor<D> = Tensor::from_data(TensorData::new(values, shape), self.device);
        Ok(tensor.cast(self.dtype))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(
        path: &Path,
        tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)],
        metadata: Option<HashMap<String, String>>,
    ) {
        let views: Vec<_> = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                let view = TensorView::new(*dtype, shape.clone(), bytes).expect("a valid view");
                (*name, view)
            })
            .collect();
        safetensors::serialize_to_file(views, metadata, path).expect("written");
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn names_metadata_and_dtypes_of_a_safetensors_file() {
        let dir = tempfile::tempdir().expect("a directory");
        let path = dir.path().join("model.safetensors");
        let kwargs = r#"{"segment": {"_type": "fraction", "numerator": 39, "denominator": 5}}"#;
        let half: Vec<u8> = [0.5f32, -1.25]
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect();
        write(
            &path,
            &[
                ("a.h", safetensors::Dtype::F16, vec![2], half),
                (
                    "a.w",
                    safetensors::Dtype::F32,
                    vec![1, 2],
                    f32_bytes(&[3.0, 4.0]),
                ),
                (
                    "a.n.num_batches_tracked",
                    safetensors::Dtype::I64,
                    vec![],
                    7i64.to_le_bytes().to_vec(),
                ),
            ],
            Some(HashMap::from([("kwargs".to_string(), kwargs.to_string())])),
        );

        let weights = Weights::open(&path).expect("opens");
        assert_eq!(weights.names(), ["a.h", "a.n.num_batches_tracked", "a.w"]);
        assert_eq!(weights.metadata("kwargs"), Some(kwargs));
        assert_eq!(weights.metadata("absent"), None);
        assert_eq!(
            weights.read("a.h").expect("reads"),
            (vec![0.5, -1.25], vec![2])
        );
        assert!(matches!(
            weights.read("a.n.num_batches_tracked"),
            Err(WeightsError::Shape { .. })
        ));
        assert!(weights.has("a.w") && !weights.has("a.x"));
    }

    #[test]
    fn a_prefix_narrows_the_view_and_adds_up() {
        let dir = tempfile::tempdir().expect("a directory");
        let path = dir.path().join("toy.safetensors");
        write(
            &path,
            &[
                (
                    "model.enc.x",
                    safetensors::Dtype::F32,
                    vec![1],
                    f32_bytes(&[1.0]),
                ),
                ("io.y", safetensors::Dtype::F32, vec![1], f32_bytes(&[2.0])),
            ],
            None,
        );

        let model = Weights::open(&path).expect("opens").with_prefix("model.");
        assert_eq!(model.names(), ["enc.x"]);
        assert!(model.has("enc.x") && !model.has("y"));
        match model.read("z") {
            Err(WeightsError::Missing(name)) => assert_eq!(name, "model.z"),
            other => panic!("{other:?}"),
        }

        let encoder = Weights::open(&path)
            .expect("opens")
            .with_prefix("model.")
            .with_prefix("enc.");
        assert_eq!(encoder.names(), ["x"]);
        assert_eq!(encoder.read("x").expect("reads"), (vec![1.0], vec![1]));
    }

    struct Held;

    impl TensorSource for Held {
        fn names(&self) -> Vec<String> {
            vec!["w".into()]
        }

        fn has(&self, name: &str) -> bool {
            name == "w"
        }

        fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), WeightsError> {
            if name == "w" {
                Ok((vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2, 3]))
            } else {
                Err(WeightsError::Missing(name.into()))
            }
        }
    }

    #[test]
    fn a_source_reads_like_a_file() {
        let weights = Weights::from_source(Box::new(Held));
        let device = Device::flex();
        let source = Source {
            weights: &weights,
            device: &device,
            dtype: DType::F32,
        };
        assert_eq!(source.tensor::<2>("w").expect("present").dims(), [2, 3]);
        assert!(matches!(
            source.tensor::<1>("w"),
            Err(WeightsError::Shape { .. })
        ));
        assert!(matches!(
            source.tensor::<2>("v"),
            Err(WeightsError::Missing(_))
        ));
        assert_eq!(weights.names(), ["w"]);
        assert_eq!(weights.metadata("x"), None);
    }

    #[test]
    fn conversion_keeps_only_the_named_tensors_in_f32() {
        let fixtures = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/roformer"
        ));
        let checkpoint = fixtures.join("tiny.ckpt");
        let dir = tempfile::tempdir().expect("a directory");
        let out = dir.path().join("half.safetensors");
        let stays = |name: &str| name.ends_with(".rotary_embed.freqs");
        convert_to_half_with(&checkpoint, &out, stays).expect("converts");

        let converted = Weights::open(&out).expect("opens");
        let Reader::SafeTensors { header, .. } = &converted.reader else {
            panic!("the conversion is not a safetensors file");
        };
        let mut kept = 0;
        for (name, info) in header.tensors() {
            let expected = if stays(&name) {
                kept += 1;
                safetensors::Dtype::F32
            } else {
                safetensors::Dtype::F16
            };
            assert_eq!(info.dtype, expected, "{name}");
        }
        assert!(kept > 0, "the rule matched nothing");
        assert_eq!(
            converted.names(),
            Weights::open(&checkpoint).expect("opens").names()
        );

        let again = dir.path().join("again.safetensors");
        assert!(matches!(
            convert_to_half_with(&fixtures.join("tiny.safetensors"), &again, stays),
            Err(WeightsError::Format(_))
        ));
    }
}
