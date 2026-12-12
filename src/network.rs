pub mod layer;
mod xavier;

use self::layer::{Layer, NonLinearizer};

/// An ordered sequence of layers with widths supplied at runtime.
///
/// ```
/// use nn::network::Network;
///
/// let network = Network::new([2, 3, 1]);
/// assert_eq!(network.layers().len(), 2);
/// ```
#[derive(Debug)]
pub struct Network {
    layers: Vec<Layer>,
}

impl Network {
    /// Builds a Xavier-initialized network from widths in input-to-output order.
    /// Each adjacent pair gives the input and perceptron counts for a sigmoid layer.
    ///
    /// # Panics
    ///
    /// Panics if fewer than two widths are supplied.
    pub fn new(widths: impl AsRef<[usize]>) -> Self {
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
                    non_linearizer: NonLinearizer::Sigmoid,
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
}
