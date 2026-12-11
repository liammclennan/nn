pub mod layer;
mod xavier;

use self::layer::Layer;

/// An ordered sequence of layers with matching adjacent dimensions.
///
/// ```
/// use nn::network::{Network, layer::Layer};
///
/// fn connect(first: Layer<2, 3>, hidden: Layer<3, 4>, last: Layer<4, 1>) {
///     let mut network = Network::new(first).then(hidden).then(last);
///     network.initialize_xavier();
/// }
/// ```
#[derive(Debug)]
pub struct Network<const INPUTS: usize, const OUTPUTS: usize, Layers> {
    layers: Layers,
}

impl<const INPUTS: usize, const OUTPUTS: usize> Network<INPUTS, OUTPUTS, Layer<INPUTS, OUTPUTS>> {
    /// Starts a network with its first layer.
    pub fn new(first: Layer<INPUTS, OUTPUTS>) -> Self {
        Self { layers: first }
    }
}

impl<const INPUTS: usize, const OUTPUTS: usize, Layers> Network<INPUTS, OUTPUTS, Layers> {
    /// Appends a layer whose input count equals the previous layer's perceptron count.
    ///
    /// ```compile_fail,E0308
    /// use nn::network::{Network, layer::Layer};
    ///
    /// fn connect(first: Layer<2, 3>, hidden: Layer<3, 4>, last: Layer<3, 1>) {
    ///     let _network = Network::new(first).then(hidden).then(last);
    /// }
    /// ```
    pub fn then<const NEXT_OUTPUTS: usize>(
        self,
        next: Layer<OUTPUTS, NEXT_OUTPUTS>,
    ) -> Network<INPUTS, NEXT_OUTPUTS, (Layers, Layer<OUTPUTS, NEXT_OUTPUTS>)> {
        Network {
            layers: (self.layers, next),
        }
    }
}
