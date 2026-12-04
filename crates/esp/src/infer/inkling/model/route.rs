// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A layer's routed experts, and the gate a loop pass's message enters by.

use std::collections::BTreeMap;

use burn::tensor::activation::sigmoid;
use burn::tensor::{IndexingUpdateOp, Int, Tensor, TensorData};

use super::super::ops::{rms, softcap};
use super::super::probe::{self, Cat};
use super::super::experts::Experts;
use super::super::weights::MessageGate;
use super::backend;
use super::stack::Stack;
use crate::infer::InferError;

impl Stack {
    /// The routed experts' answer for each token of `x`.
    pub(super) fn experts_of(&self, bank: &Experts, layer: usize, x: Tensor<2>) -> Result<Tensor<2>, InferError> {
        let text = &self.config.text_config;
        let w = self.weights.layer(layer);
        let [tokens, hidden] = x.dims();
        let (experts, chosen, intermediate) = (text.n_routed_experts, text.num_experts_per_tok, text.intermediate_size);
        let router = probe::span(Cat::Router);
        let scores = sigmoid(x.clone().matmul(w.router.get())).into_data().try_to_vec::<f32>().map_err(backend)?;
        drop(router);
        let topk = probe::span(Cat::TopK);
        // Per expert: the tokens routed to it and each one's weight.
        let mut routed: BTreeMap<usize, (Vec<i64>, Vec<f32>)> = BTreeMap::new();
        for token in 0..tokens {
            let row = &scores[token * experts..(token + 1) * experts];
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| (row[b] + w.router_bias[b]).total_cmp(&(row[a] + w.router_bias[a])));
            let total: f32 = order[..chosen].iter().map(|&expert| row[expert]).sum();
            for &expert in &order[..chosen] {
                let entry = routed.entry(expert).or_default();
                entry.0.push(token as i64);
                entry.1.push(row[expert] / (total + 1e-20) * text.route_scale as f32);
            }
        }
        drop(topk);
        let _span = probe::span(Cat::ExpertMul);
        let mut out = Tensor::<2>::zeros([tokens, hidden], &self.device);
        for (expert, (tokens_of, weights)) in routed {
            let held = bank.get(layer, expert)?;
            let count = tokens_of.len();
            let rows = Tensor::<1, Int>::from_data(TensorData::new(tokens_of, [count]), &self.device);
            let both = x.clone().select(0, rows.clone()).matmul(held.gate_up.clone());
            let gate = both.clone().slice([0..count, 0..intermediate]);
            let up = both.slice([0..count, intermediate..2 * intermediate]);
            let inner = softcap(gate.clone(), text.mlp_gate_softcap) * sigmoid(gate) * softcap(up, text.mlp_up_softcap);
            let weights = Tensor::<2>::from_data(TensorData::new(weights, [count, 1]), &self.device);
            out = out.select_assign(0, rows, inner.matmul(held.down.clone()) * weights, IndexingUpdateOp::Add);
        }
        Ok(out)
    }
}

/// `(1 - forget) * x + gain * message`, both gates read from the pair.
pub(super) fn admit(gate: &MessageGate, x: Tensor<2>, message: Tensor<2>, epsilon: f64) -> Tensor<2> {
    let pair = Tensor::cat(vec![rms(x.clone(), epsilon), rms(message.clone(), epsilon)], 1);
    let inner = pair.matmul(gate.down.get());
    let forget = inner.clone().matmul(gate.forget.get()).tanh();
    let gain = inner.matmul(gate.gain.get()).tanh();
    (forget.neg().add_scalar(1.0)) * x + gain * message
}
