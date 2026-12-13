pub mod layer;
mod xavier;

use self::layer::{Layer, NonLinearizer};

/// An ordered sequence of layers with widths supplied at runtime.
///
/// ```
/// use nn::network::Network;
/// use nn::network::layer::NonLinearizer;
///
/// let network = Network::new([2, 3, 1], NonLinearizer::Sigmoid);
/// assert_eq!(network.layers().len(), 2);
/// ```
#[derive(Debug)]
pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    /// Builds a Xavier-initialized network from widths in input-to-output order.
    /// Each adjacent pair gives the input and perceptron counts for a layer.
    ///
    /// # Panics
    ///
    /// Panics if fewer than two widths are supplied.
    pub fn new(widths: impl AsRef<[usize]>, non_linearizer: NonLinearizer) -> Self {
        let widths = widths.as_ref();
        assert!(widths.len() >= 2, "a network needs input and output widths");

        let layers = widths
            .windows(2)
            .map(|pair| {
                let inputs = pair[0];
                let outputs = pair[1];
                Layer {
                    inputs,
                    weights: (0..outputs).map(|_| vec![0.0; inputs]).collect(),
                    biases: vec![0.0; outputs],
                    non_linearizer,
                }
            })
            .collect();
        let mut network = Self { layers };
        network.initialize_xavier();
        network
    }

    /// Returns the layers in input-to-output order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Runs the inputs through each layer and returns the final layer's activations.
    ///
    /// # Panics
    ///
    /// Panics if the input count differs from the first layer's input width.
    pub fn infer(&self, inputs: &[f64]) -> Vec<f64> {
        let (first, remaining) = self
            .layers
            .split_first()
            .expect("a network has at least one layer");
        let mut activations = first.activate(inputs);
        for layer in remaining {
            activations = layer.activate(activations);
        }
        activations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activate_a_network() {
        let network = Network::new([2, 3, 4, 2], NonLinearizer::Sigmoid);
        let inputs = [0.25, 0.75];
        let layers = network.layers();
        let first = layers[0].activate(inputs);
        let second = layers[1].activate(first);
        let expected = layers[2].activate(second);

        assert_eq!(network.infer(&inputs), expected);
    }

    #[test]
    #[should_panic(expected = "input count must match the layer")]
    fn rejects_wrong_input_width() {
        Network::new([2, 1], NonLinearizer::Sigmoid).infer(&[0.25]);
    }
}
