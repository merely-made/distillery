use burn::prelude::Tensor;

pub(crate) const MAX_SCORES: usize = 1 << 26;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Kernel;

impl Kernel {
    pub(crate) fn for_shape(_rows: usize, _inner: usize, _columns: usize) -> Self {
        Self
    }

    pub(crate) fn for_attention(_sequence: usize) -> Self {
        Self
    }
}

pub(crate) fn matmul<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>, _kernel: Kernel) -> Tensor<D> {
    lhs.matmul(rhs)
}

pub(crate) fn softmax<const D: usize>(_x: &Tensor<D>) -> Option<Tensor<D>> {
    None
}

pub(crate) struct RotaryTables;

impl RotaryTables {
    pub(crate) fn new(_cos: &Tensor<1>, _sin: &Tensor<1>) -> Option<Self> {
        None
    }
}

pub(crate) fn attention(
    _qkv: &Tensor<3>,
    _gates: &Tensor<3>,
    _rotary: &RotaryTables,
    _heads: usize,
) -> Option<Tensor<3>> {
    None
}
