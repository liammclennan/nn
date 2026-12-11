use rand::Rng;

use super::{Network, TypedNetwork, layer::Layer};

impl Network {
    /// Replaces every layer's weights with Xavier uniform samples and zeros its biases.
    pub fn initialize_xavier(&mut self) {
        let mut rng = rand::rng();
        for layer in &mut self.layers {
            let limit = xavier_limit(layer.inputs, layer.weights.len());
            layer.biases.fill(0.0);
            for weights in &mut layer.weights {
                initialize_weights(weights, limit, &mut rng);
            }
        }
    }
}

impl<const INPUTS: usize, const OUTPUTS: usize, Layers: InitializeXavier>
    TypedNetwork<INPUTS, OUTPUTS, Layers>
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
        let limit = xavier_limit(INPUTS, OUTPUTS);

        for perceptron in &mut self.perceptrons {
            perceptron.bias = 0.0;
            initialize_weights(&mut perceptron.weights, limit, rng);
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

fn xavier_limit(inputs: usize, outputs: usize) -> f64 {
    // A layer with no inputs or outputs has no weights to sample.
    let fan_sum = (inputs as f64 + outputs as f64).max(1.0);
    (6.0 / fan_sum).sqrt()
}

fn initialize_weights(weights: &mut [f64], limit: f64, rng: &mut impl Rng) {
    for weight in weights {
        *weight = rng.random_range(-limit..limit);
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
        let mut network = Network::from_layer(layer::<2, 4>())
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

    #[test]
    fn builds_and_initializes_layers_from_widths() {
        let widths = vec![2, 4, 20, 0, 1];
        let network = Network::new(widths.as_slice());

        assert_eq!(network.layers().len(), 4);
        for (layer, pair) in network.layers().iter().zip(widths.windows(2)) {
            let inputs = pair[0];
            let outputs = pair[1];
            let limit = (6.0 / (inputs + outputs) as f64).sqrt();

            assert_eq!(layer.inputs, inputs);
            assert_eq!(layer.weights.len(), outputs);
            assert_eq!(layer.biases, vec![0.0; outputs]);
            assert!(matches!(layer.non_linearizer, NonLinearizer::Sigmoid));
            for weights in &layer.weights {
                assert_eq!(weights.len(), inputs);
                assert!(
                    weights
                        .iter()
                        .all(|weight| (-limit..=limit).contains(weight))
                );
            }
        }
        assert!(
            network.layers()[0]
                .weights
                .iter()
                .flatten()
                .any(|&weight| weight != 0.0)
        );
    }

    #[test]
    #[should_panic(expected = "a network needs input and output widths")]
    fn rejects_widths_without_a_layer() {
        Network::new([2]);
    }
}
