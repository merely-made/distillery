use burn::prelude::*;
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::module::embedding;
use burn::tensor::{DType, TensorData};

use super::config::Config;
use super::layers::{Linear, Result, exact};
use crate::audio::Cancelled;
use crate::audio::weights::Source;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emission {
    pub token: usize,
    pub frame: usize,
    pub duration: usize,
}

struct Lstm {
    input: Linear,
    recurrent: Linear,
}

impl Lstm {
    fn load(source: &Source, name: &str, layer: usize, size: usize) -> Result<Self> {
        Ok(Self {
            input: Linear::load_named(source, name, &format!("ih_l{layer}"), size, 4 * size)?,
            recurrent: Linear::load_named(source, name, &format!("hh_l{layer}"), size, 4 * size)?,
        })
    }

    fn step(&self, x: Tensor<2>, state: &(Tensor<2>, Tensor<2>)) -> (Tensor<2>, Tensor<2>) {
        let gates = self.input.forward(x) + self.recurrent.forward(state.0.clone());
        let size = gates.dims()[1] / 4;
        let gate = |index: usize| gates.clone().narrow(1, index * size, size);
        let cell = sigmoid(gate(1)) * state.1.clone() + sigmoid(gate(0)) * gate(2).tanh();
        (sigmoid(gate(3)) * cell.clone().tanh(), cell)
    }
}

type State = Vec<(Tensor<2>, Tensor<2>)>;

pub struct Transducer {
    embedding: Tensor<2>,
    lstm: Vec<Lstm>,
    projector: Linear,
    head: Linear,
    durations: Vec<usize>,
}

impl Transducer {
    pub fn load(source: &Source, config: &Config) -> Result<Self> {
        let size = config.decoder_hidden;
        Ok(Self {
            embedding: exact(source, "decoder.embedding.weight", [config.vocab, size])?,
            lstm: (0..config.decoder_layers)
                .map(|layer| Lstm::load(source, "decoder.lstm", layer, size))
                .collect::<Result<_>>()?,
            projector: Linear::load(source, "decoder.decoder_projector", size, size)?,
            head: Linear::load(
                source,
                "joint.head",
                size,
                config.vocab + config.durations.len(),
            )?,
            durations: config.durations.clone(),
        })
    }

    fn blank(&self) -> usize {
        self.embedding.dims()[0] - 1
    }

    fn start(&self) -> State {
        let size = self.embedding.dims()[1];
        let zeros = || {
            Tensor::zeros(
                [1, size],
                (&self.embedding.device(), self.embedding.dtype()),
            )
        };
        self.lstm.iter().map(|_| (zeros(), zeros())).collect()
    }

    fn predict(&self, token: usize, state: &mut State) -> Tensor<2> {
        let index = Tensor::<2, Int>::from_data(
            TensorData::new(vec![token as i64], [1, 1]),
            &self.embedding.device(),
        );
        let mut x = embedding(self.embedding.clone(), index).squeeze_dim::<2>(1);
        for (lstm, state) in self.lstm.iter().zip(state.iter_mut()) {
            *state = lstm.step(x, state);
            x = state.0.clone();
        }
        self.projector.forward(x)
    }

    fn join(&self, frame: Tensor<2>, prediction: Tensor<2>) -> Tensor<2> {
        self.head.forward(relu(frame + prediction))
    }

    #[must_use]
    pub fn lattice(&self, encoded: Tensor<2>, tokens: &[usize]) -> Vec<f32> {
        let mut state = self.start();
        tokens
            .iter()
            .flat_map(|token| {
                let prediction = self.predict(*token, &mut state);
                floats(self.join(encoded.clone(), prediction))
            })
            .collect()
    }

    pub fn decode(
        &self,
        encoded: Tensor<2>,
        max_symbols: usize,
        cancel: &dyn Fn() -> bool,
    ) -> std::result::Result<Vec<Emission>, Cancelled> {
        let [frames, _] = encoded.dims();
        let blank = self.blank();
        let mut state = self.start();
        let mut prediction = self.predict(blank, &mut state);
        let mut emissions = Vec::new();
        let (mut frame, mut symbols) = (0, 0);
        while frame < frames {
            if cancel() {
                return Err(Cancelled);
            }
            let scores = floats(self.join(encoded.clone().narrow(0, frame, 1), prediction.clone()));
            let (tokens, durations) = scores.split_at(blank + 1);
            let token = best(tokens);
            let duration = self.durations[best(durations)];
            let mut advance = duration;
            if token == blank {
                advance = advance.max(1);
            } else {
                emissions.push(Emission {
                    token,
                    frame,
                    duration,
                });
                prediction = self.predict(token, &mut state);
                symbols += 1;
                if symbols >= max_symbols {
                    advance = advance.max(1);
                }
            }
            if advance > 0 {
                symbols = 0;
            }
            frame += advance;
        }
        Ok(emissions)
    }
}

fn floats(tensor: Tensor<2>) -> Vec<f32> {
    tensor
        .cast(DType::F32)
        .into_data()
        .try_to_vec()
        .expect("cast to f32")
}

fn best(scores: &[f32]) -> usize {
    let mut best = 0;
    for (index, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_of_equal_scores_wins() {
        assert_eq!(best(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(best(&[0.0]), 0);
    }
}
