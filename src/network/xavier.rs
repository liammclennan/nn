use rand::Rng;

use super::{Network, layer::Layer};

impl<const INPUTS: usize, const OUTPUTS: usize, Layers: InitializeXavier>
    Network<INPUTS, OUTPUTS, Layers>
{
    /// Replaces every layer's weights with Xavier uniform samples and zeros its biases.
    ///
    /// Each layer samples independently for every weight from `[-limit, limit)`,
    /// where `limit = sqrt(6 / (fan_in + fan_out))` for that layer.
    pub fn initialize_xavier(&mut self) {
        self.layers.initialize_xavier(&mut rand::rng());
    }
}

pub trait InitializeXavier {
    fn initialize_xavier(&mut self, rng: &mut impl Rng);
}

impl<const INPUTS: usize, const OUTPUTS: usize> InitializeXavier for Layer<INPUTS, OUTPUTS> {
    fn initialize_xavier(&mut self, rng: &mut impl Rng) {
        // An empty layer has no weights to sample.
        let fan_sum = (INPUTS as f64 + OUTPUTS as f64).max(1.0);
        let limit = (6.0 / fan_sum).sqrt();

        for perceptron in &mut self.perceptrons {
            perceptron.bias = 0.0;
            for weight in &mut perceptron.weights {
                *weight = rng.random_range(-limit..limit);
            }
        }
    }
}

impl<Previous: InitializeXavier, const INPUTS: usize, const OUTPUTS: usize> InitializeXavier
    for (Previous, Layer<INPUTS, OUTPUTS>)
{
    fn initialize_xavier(&mut self, rng: &mut impl Rng) {
        let (previous, last) = self;
        previous.initialize_xavier(rng);
        last.initialize_xavier(rng);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::layer::{NonLinearizer, Perceptron};

    fn layer<const INPUTS: usize, const OUTPUTS: usize>() -> Layer<INPUTS, OUTPUTS> {
        Layer {
            perceptrons: std::array::from_fn(|_| Perceptron {
                weights: [f64::NAN; INPUTS],
                bias: 1.0,
            }),
            non_linearizer: NonLinearizer::Sigmoid,
        }
    }

    fn assert_initialized<const INPUTS: usize, const OUTPUTS: usize>(
        layer: &Layer<INPUTS, OUTPUTS>,
        limit: f64,
    ) {
        for perceptron in &layer.perceptrons {
            assert_eq!(perceptron.bias, 0.0);
            for weight in perceptron.weights {
                assert!((-limit..=limit).contains(&weight));
            }
        }
    }

    #[test]
    fn initializes_each_layer_using_its_own_dimensions() {
        let mut network = Network::new(layer::<2, 4>())
            .then(layer::<4, 20>())
            .then(layer::<20, 0>())
            .then(layer::<0, 1>());

        network.initialize_xavier();

        let (((first, hidden), empty), bias_only) = &network.layers;
        assert_initialized(first, 1.0);
        assert_initialized(hidden, 0.5);
        assert!(empty.perceptrons.is_empty());
        assert_eq!(bias_only.perceptrons[0].bias, 0.0);
    }
}
