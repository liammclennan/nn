use rand::Rng;

use super::Network;

impl Network {
    /// Replaces every layer's weights with Xavier uniform samples and zeros its biases.
    ///
    /// Each layer samples independently for every weight from `[-limit, limit)`,
    /// where `limit = sqrt(6 / (fan_in + fan_out))` for that layer.
    pub fn initialize_xavier(&mut self) {
        let mut rng = rand::rng();
        for layer in &mut self.layers {
            // An empty layer has no weights to sample.
            let fan_sum = (layer.inputs as f64 + layer.weights.len() as f64).max(1.0);
            let limit = (6.0 / fan_sum).sqrt();
            layer.biases.fill(0.0);
            for weight in layer.weights.iter_mut().flatten() {
                *weight = rng.random_range(-limit..limit);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::layer::NonLinearizer;

    #[test]
    fn builds_and_initializes_layers_from_widths() {
        let widths = vec![2, 4, 20, 0, 1];
        let network = Network::new(widths.as_slice(), NonLinearizer::Sigmoid);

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
        Network::new([2], NonLinearizer::Sigmoid);
    }
}
