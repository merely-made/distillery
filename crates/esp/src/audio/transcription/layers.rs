use burn::prelude::*;
use burn::tensor::module::{conv1d, conv2d, layer_norm};
use burn::tensor::ops::ConvOptions;

use crate::audio::weights::{Source, WeightsError};

pub(super) type Result<T> = std::result::Result<T, WeightsError>;

pub(super) fn exact<const D: usize>(
    source: &Source,
    name: &str,
    shape: [usize; D],
) -> Result<Tensor<D>> {
    let tensor = source.tensor::<D>(name)?;
    if tensor.dims() == shape {
        Ok(tensor)
    } else {
        Err(WeightsError::Format(format!(
            "{name} is {:?}, and the config makes it {shape:?}",
            tensor.dims()
        )))
    }
}

fn bias(source: &Source, name: &str, size: usize) -> Result<Option<Tensor<1>>> {
    let name = format!("{name}.bias");
    source
        .weights
        .has(&name)
        .then(|| exact(source, &name, [size]))
        .transpose()
}

pub(super) struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}

impl Linear {
    pub(super) fn load(source: &Source, name: &str, from: usize, to: usize) -> Result<Self> {
        Ok(Self {
            weight: exact(source, &format!("{name}.weight"), [to, from])?.swap_dims(0, 1),
            bias: bias(source, name, to)?,
        })
    }

    pub(super) fn load_named(
        source: &Source,
        name: &str,
        part: &str,
        from: usize,
        to: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: exact(source, &format!("{name}.weight_{part}"), [to, from])?.swap_dims(0, 1),
            bias: Some(exact(source, &format!("{name}.bias_{part}"), [to])?),
        })
    }

    pub(super) fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let mut dims = x.dims();
        let [from, to] = self.weight.dims();
        let rows = x.shape().num_elements() / from;
        let y = x.reshape([rows, from]).matmul(self.weight.clone());
        let y = match &self.bias {
            Some(bias) => y + bias.clone().unsqueeze(),
            None => y,
        };
        dims[D - 1] = to;
        y.reshape(dims)
    }
}

pub(super) struct LayerNorm {
    gain: Tensor<1>,
    shift: Tensor<1>,
}

impl LayerNorm {
    pub(super) fn load(source: &Source, name: &str, size: usize) -> Result<Self> {
        Ok(Self {
            gain: exact(source, &format!("{name}.weight"), [size])?,
            shift: exact(source, &format!("{name}.bias"), [size])?,
        })
    }

    pub(super) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        layer_norm(x, self.gain.clone(), Some(self.shift.clone()), 1e-5)
    }
}

pub(super) struct Conv1d {
    weight: Tensor<3>,
    bias: Option<Tensor<1>>,
    groups: usize,
}

impl Conv1d {
    pub(super) fn load(
        source: &Source,
        name: &str,
        [from, to]: [usize; 2],
        kernel: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: exact(
                source,
                &format!("{name}.weight"),
                [to, from / groups, kernel],
            )?,
            bias: bias(source, name, to)?,
            groups,
        })
    }

    pub(super) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let padding = (self.weight.dims()[2] - 1) / 2;
        conv1d(
            x,
            self.weight.clone(),
            self.bias.clone(),
            ConvOptions::new([1], [padding], [1], self.groups),
        )
    }
}

pub(super) struct Conv2d {
    weight: Tensor<4>,
    bias: Option<Tensor<1>>,
    stride: usize,
    groups: usize,
}

impl Conv2d {
    pub(super) fn load(
        source: &Source,
        name: &str,
        [from, to]: [usize; 2],
        kernel: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: exact(
                source,
                &format!("{name}.weight"),
                [to, from / groups, kernel, kernel],
            )?,
            bias: bias(source, name, to)?,
            stride,
            groups,
        })
    }

    pub(super) fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let padding = (self.weight.dims()[2] - 1) / 2;
        conv2d(
            x,
            self.weight.clone(),
            self.bias.clone(),
            ConvOptions::new([self.stride; 2], [padding; 2], [1; 2], self.groups),
        )
    }
}

pub(super) struct BatchNorm {
    gain: Tensor<3>,
    shift: Tensor<3>,
}

impl BatchNorm {
    pub(super) fn load(source: &Source, name: &str, size: usize) -> Result<Self> {
        let part = |part: &str| exact::<1>(source, &format!("{name}.{part}"), [size]);
        let gain = part("weight")? / (part("running_var")? + 1e-5).sqrt();
        let shift = part("bias")? - part("running_mean")? * gain.clone();
        Ok(Self {
            gain: gain.reshape([1, size, 1]),
            shift: shift.reshape([1, size, 1]),
        })
    }

    pub(super) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x * self.gain.clone() + self.shift.clone()
    }
}
