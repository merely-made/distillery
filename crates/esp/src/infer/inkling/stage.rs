mod served;

pub use served::{InklingStage, LocalStages};

use burn::tensor::{Device, Tensor};

use super::InklingConfig;
use crate::infer::InferError;
use crate::infer::decoder::stage::{HIDDEN, LayerRange, NamedTensor, WireCall, WireLimits, decode_tensors, encode_tensors};

pub const OUTPUT: &str = "output";
pub const SAVED: &str = "saved";
pub const CAPTURED: &str = "captured";

#[derive(Clone, Debug)]
pub struct StagePass {
    pub hidden: Tensor<2>,
    pub saved: Vec<Tensor<2>>,
    pub captured: Vec<Tensor<2>>,
    pub finished: bool,
}

pub trait InklingStages: std::fmt::Debug + Send + Sync {
    fn forward(&self, call: WireCall, pass: StagePass) -> Result<StagePass, InferError>;
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError>;
}

pub fn stage_cuts(config: &InklingConfig) -> [usize; 4] {
    let text = &config.text_config;
    [0, text.loop_config.core_start, text.loop_config.core_end, text.num_hidden_layers]
}

pub fn validate_range(config: &InklingConfig, range: LayerRange) -> Result<(), InferError> {
    let cuts = stage_cuts(config);
    range.validate(config.text_config.num_hidden_layers)?;
    if !cuts.contains(&range.first) || !cuts.contains(&range.end) {
        return Err(InferError::InvalidConfig(format!(
            "inkling: a stage is cut only at layers {cuts:?}, not {}..{}",
            range.first, range.end
        )));
    }
    Ok(())
}

fn max_tensors(config: &InklingConfig) -> usize {
    let text = &config.text_config;
    let captured = config.mtp_config.as_ref().map_or(0, |head| head.captured_visits().len());
    1 + text.num_hidden_layers.div_ceil(text.n_layers_per_attn_res_block) + captured
}

pub fn encode_pass(pass: StagePass, limit: usize) -> Result<Vec<u8>, InferError> {
    let first = if pass.finished { OUTPUT } else { HIDDEN };
    let mut list = vec![NamedTensor::of(first, pass.hidden)?];
    for t in pass.saved {
        list.push(NamedTensor::of(SAVED, t)?);
    }
    for t in pass.captured {
        list.push(NamedTensor::of(CAPTURED, t)?);
    }
    encode_tensors(&list, limit)
}

pub fn decode_pass(
    bytes: &[u8],
    config: &InklingConfig,
    max_tokens: usize,
    limit: usize,
    device: &Device,
) -> Result<StagePass, InferError> {
    let limits = WireLimits { names: &[HIDDEN, OUTPUT, SAVED, CAPTURED], max_tensors: max_tensors(config), max_bytes: limit };
    let mut list = decode_tensors(bytes, limits)?.into_iter();
    let first = list.next().expect("a frame holds a tensor");
    let width = config.text_config.hidden_size;
    let tokens = match first.shape.as_slice() {
        &[tokens, w] if w == width && tokens <= max_tokens => tokens,
        _ => return Err(InferError::InvalidRequest("inkling stage: pass shape".into())),
    };
    let finished = match first.name.as_str() {
        OUTPUT => true,
        HIDDEN => false,
        _ => return Err(InferError::InvalidRequest("inkling stage: a pass opens with its state".into())),
    };
    let mut pass = StagePass { hidden: first.tensor(device)?, saved: Vec::new(), captured: Vec::new(), finished };
    for t in list {
        if t.shape != [tokens, width] {
            return Err(InferError::InvalidRequest("inkling stage: pass shape".into()));
        }
        match t.name.as_str() {
            SAVED if pass.captured.is_empty() && !finished => pass.saved.push(t.tensor(device)?),
            CAPTURED => pass.captured.push(t.tensor(device)?),
            _ => return Err(InferError::InvalidRequest("inkling stage: pass order".into())),
        }
    }
    Ok(pass)
}
