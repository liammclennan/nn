#[derive(Clone, Copy, Debug)]
pub enum NonLinearizer {
    Default,
    Sigmoid,
}

/// A layer whose dimensions are set at runtime.
#[derive(Debug)]
pub struct Layer {
    pub inputs: usize,
    /// One row of input weights per perceptron.
    pub weights: Vec<Vec<f64>>,
    pub biases: Vec<f64>,
    pub non_linearizer: NonLinearizer,
}

impl Layer {
    /// Returns one activation per perceptron, in layer order.
    ///
    /// # Panics
    ///
    /// Panics if the input count, weight rows, or biases do not match the layer's dimensions.
    pub fn activate(&self, inputs: impl AsRef<[f64]>) -> Vec<f64> {
        let inputs = inputs.as_ref();
        assert_eq!(
            inputs.len(),
            self.inputs,
            "input count must match the layer"
        );
        assert_eq!(
            self.weights.len(),
            self.biases.len(),
            "each perceptron needs a bias"
        );

        self.weights
            .iter()
            .zip(&self.biases)
            .map(|(weights, &bias)| activate_perceptron(inputs, weights, bias, self.non_linearizer))
            .collect()
    }
}

fn activate_perceptron(
    inputs: &[f64],
    weights: &[f64],
    bias: f64,
    non_linearizer: NonLinearizer,
) -> f64 {
    assert_eq!(inputs.len(), weights.len(), "each input needs a weight");
    let raw_activation = inputs
        .iter()
        .zip(weights)
        .map(|(input, weight)| weight * input)
        .sum::<f64>()
        + bias;

    match non_linearizer {
        NonLinearizer::Sigmoid => sigmoid(raw_activation),
        NonLinearizer::Default => {
            unimplemented!("Default activation is not implemented")
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp_x = x.exp();
        exp_x / (1.0 + exp_x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_eq;

    #[test]
    fn activates_each_perceptron_in_order() {
        let layer = Layer {
            inputs: 2,
            weights: vec![vec![1.0, 0.0], vec![0.0, -1.0]],
            biases: vec![1.0, 0.0],
            non_linearizer: NonLinearizer::Sigmoid,
        };

        assert_eq!(layer.activate([2.0, 4.0]), [sigmoid(3.0), sigmoid(-4.0)],);
    }
}
