pub mod layer;
mod xavier;

use self::layer::{DynamicLayer, Layer, NonLinearizer};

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
    layers: Vec<DynamicLayer>,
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
                DynamicLayer {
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
    pub fn layers(&self) -> &[DynamicLayer] {
        &self.layers
    }

    /// Starts a statically sized network with a caller-supplied layer.
    pub fn from_layer<const INPUTS: usize, const OUTPUTS: usize>(
        first: Layer<INPUTS, OUTPUTS>,
    ) -> TypedNetwork<INPUTS, OUTPUTS, Layer<INPUTS, OUTPUTS>> {
        TypedNetwork { layers: first }
    }
}

/// An ordered sequence of layers with dimensions checked at compile time.
#[derive(Debug)]
pub struct TypedNetwork<const INPUTS: usize, const OUTPUTS: usize, Layers> {
    layers: Layers,
}

impl<const INPUTS: usize, const OUTPUTS: usize, Layers> TypedNetwork<INPUTS, OUTPUTS, Layers> {
    /// Appends a layer whose input count equals the previous layer's perceptron count.
    ///
    /// ```compile_fail,E0308
    /// use nn::network::{Network, layer::Layer};
    ///
    /// fn connect(first: Layer<2, 3>, hidden: Layer<3, 4>, last: Layer<3, 1>) {
    ///     let _network = Network::from_layer(first).then(hidden).then(last);
    /// }
    /// ```
    pub fn then<const NEXT_OUTPUTS: usize>(
        self,
        next: Layer<OUTPUTS, NEXT_OUTPUTS>,
    ) -> TypedNetwork<INPUTS, NEXT_OUTPUTS, (Layers, Layer<OUTPUTS, NEXT_OUTPUTS>)> {
        TypedNetwork {
            layers: (self.layers, next),
        }
    }
}
