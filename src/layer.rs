pub enum NonLinearizer {
    Default, Sigmoid,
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
            NonLinearizer::Default | NonLinearizer::Relu => {
                unimplemented!("Default and ReLU activations are not implemented")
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
}