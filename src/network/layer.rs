#[derive(Clone, Copy, Debug)]
pub enum NonLinearizer {
   Default,Sigmoid,
}

/// A layer whose dimensions are set at runtime.
#[derive(Debug)]
pub struct DynamicLayer {
    pub inputs: usize,
    /// One row of input weights per perceptron.
    pub weights: Vec<Vec<f64>>,
    pub biases: Vec<f64>,
    pub non_linearizer: NonLinearizer,
}

#[derive(std::fmt::Debug)]
pub struct Layer<const INPUTS: usize, const PERCEPTRONS: usize> {
    pub perceptrons: [Perceptron<INPUTS>; PERCEPTRONS],
    pub non_linearizer: NonLinearizer,
}

impl<const INPUTS: usize, const PERCEPTRONS: usize> Layer<INPUTS, PERCEPTRONS> {
    pub fn activate(&self, inputs: [f64; INPUTS]) -> [f64; PERCEPTRONS] {
        std::array::from_fn(|i| self.perceptrons[i].activate(inputs, self.non_linearizer))
    }
}

#[derive(std::fmt::Debug)]
pub struct Perceptron<const INPUTS: usize> {
    pub weights: [f64; INPUTS],
    pub bias: f64,
}

impl<const INPUTS: usize> Perceptron<INPUTS> {
    pub fn activate(&self, inputs: [f64; INPUTS], non_linearizer: NonLinearizer) -> f64 {
        let mut products = [0.0; INPUTS];
        for i in 0..INPUTS {
            products[i] = self.weights[i] * inputs[i];
        }

        let raw_activation = products.iter().sum::<f64>() + self.bias;

        match non_linearizer {
            NonLinearizer::Sigmoid => sigmoid(raw_activation),
            _ => {
                unimplemented!("Default activation is not implemented")
            }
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
    use std::{assert_eq};
    use super::*;

    #[test]
    fn make_perceptron() {
        let p = Perceptron { weights: [1.,2.,3.], bias: 6., };
        assert_eq!(p.activate([5.,4.,3.], NonLinearizer::Sigmoid), sigmoid(5. + 2. * 4. + 3. * 3. + 6.));
    }

    #[test]
    fn activates_each_perceptron_in_order() {
        let layer = Layer {
            non_linearizer: NonLinearizer::Sigmoid,
            perceptrons: [
                Perceptron {
                    weights: [1.0, 0.0],
                    bias: 1.0,
                },
                Perceptron {
                    weights: [0.0, -1.0],
                    bias: 0.0,
                },
            ],
        };

        assert_eq!(
            layer.activate([2.0, 4.0]),
            [sigmoid(3.0), sigmoid(-4.0)],
        );
    }
}
