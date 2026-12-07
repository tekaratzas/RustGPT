use ndarray::{Array2, Axis};
use rand_distr::{Distribution, Normal};

use crate::{
    adam::Adam,
    llm::{FeedForwardCheckpoint, Layer, WeightMatrix},
};

pub struct FeedForward {
    w1: Array2<f32>,
    b1: Array2<f32>,
    w2: Array2<f32>,
    b2: Array2<f32>,

    // Cached values for backward pass
    input: Option<Array2<f32>>,
    hidden_pre_activation: Option<Array2<f32>>,
    hidden_post_activation: Option<Array2<f32>>,

    optimizer_w1: Adam,
    optimizer_b1: Adam,
    optimizer_w2: Adam,
    optimizer_b2: Adam,
}

impl FeedForward {
    /// Initialize a feedforward layer with random weights
    pub fn new(embedding_dim: usize, hidden_dim: usize) -> Self {
        let mut rng = rand::rng();

        // Xavier/He initialization for w1: std = sqrt(2 / fan_in)
        let std_w1 = (2.0 / embedding_dim as f32).sqrt();
        let normal_w1 = Normal::new(0.0, std_w1).unwrap();

        // Xavier/He initialization for w2: std = sqrt(2 / fan_in)
        let std_w2 = (2.0 / hidden_dim as f32).sqrt();
        let normal_w2 = Normal::new(0.0, std_w2).unwrap();

        FeedForward {
            w1: Array2::from_shape_fn((embedding_dim, hidden_dim), |_| normal_w1.sample(&mut rng)),
            b1: Array2::zeros((1, hidden_dim)), // Bias initialized to 0
            w2: Array2::from_shape_fn((hidden_dim, embedding_dim), |_| normal_w2.sample(&mut rng)),
            b2: Array2::zeros((1, embedding_dim)), // Bias initialized to 0
            input: None,
            hidden_pre_activation: None,
            hidden_post_activation: None,
            optimizer_w1: Adam::new((embedding_dim, hidden_dim)),
            optimizer_b1: Adam::new((1, hidden_dim)),
            optimizer_w2: Adam::new((hidden_dim, embedding_dim)),
            optimizer_b2: Adam::new((1, embedding_dim)),
        }
    }

    pub fn gelu(x: f32) -> f32 {
        let c = (2.0_f32 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
    }

    pub fn gelu_derivative(x: f32) -> f32 {
        let c = (2.0_f32 / std::f32::consts::PI).sqrt();
        let inner = c * (x + 0.044715 * x * x * x);
        let tanh_inner = inner.tanh();
        0.5 * (1.0 + tanh_inner)
            + 0.5 * x * (1.0 - tanh_inner * tanh_inner) * c * (1.0 + 3.0 * 0.044715 * x * x)
    }

    pub fn export_checkpoint(&self) -> FeedForwardCheckpoint {
        FeedForwardCheckpoint {
            w1: WeightMatrix::from_ndarray(&self.w1),
            b1: WeightMatrix::from_ndarray(&self.b1),
            w2: WeightMatrix::from_ndarray(&self.w2),
            b2: WeightMatrix::from_ndarray(&self.b2),
        }
    }

    pub fn restore_checkpoint(&mut self, checkpoint: &FeedForwardCheckpoint) -> Result<(), String> {
        self.w1 = checkpoint.w1.to_ndarray()?;
        self.b1 = checkpoint.b1.to_ndarray()?;
        self.w2 = checkpoint.w2.to_ndarray()?;
        self.b2 = checkpoint.b2.to_ndarray()?;
        Ok(())
    }
}

impl Layer for FeedForward {
    fn layer_type(&self) -> &str {
        "FeedForward"
    }

    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        // Unwrap cached values
        let (Some(input), Some(hidden_pre_activation), Some(hidden_post_activation)) = (
            self.input.as_ref(),
            self.hidden_pre_activation.as_ref(),
            self.hidden_post_activation.as_ref(),
        ) else {
            return grads.clone();
        };

        // Compute gradients for W2 and b2
        let grad_w2 = hidden_post_activation.t().dot(grads);
        let grad_b2 = grads.sum_axis(Axis(0)).insert_axis(Axis(0)); // Shape: [1, embedding_dim]

        // Gradient w.r.t. hidden_post_activation
        let grad_hidden_post_activation = grads.dot(&self.w2.t());

        // Gradient through GELU
        let gelu_grad = hidden_pre_activation.mapv(Self::gelu_derivative);
        let grad_hidden_pre_activation = grad_hidden_post_activation * gelu_grad;

        // Gradient w.r.t. W1 and b1
        let grad_w1 = input.t().dot(&grad_hidden_pre_activation);
        let grad_b1 = grad_hidden_pre_activation
            .sum_axis(Axis(0))
            .insert_axis(Axis(0)); // Shape: [1, hidden_dim]

        // Gradient w.r.t. input (through feed-forward computation)
        let grad_input_feedforward = grad_hidden_pre_activation.dot(&self.w1.t());

        // Update parameters via Adam optimizer
        self.optimizer_w2.step(&mut self.w2, &grad_w2, lr);
        self.optimizer_b2.step(&mut self.b2, &grad_b2, lr);
        self.optimizer_w1.step(&mut self.w1, &grad_w1, lr);
        self.optimizer_b1.step(&mut self.b1, &grad_b1, lr);

        grad_input_feedforward
    }

    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        let hidden_pre_activation = input.dot(&self.w1) + &self.b1;
        let hidden_post_activation = hidden_pre_activation.mapv(Self::gelu); // GELU

        let output = hidden_post_activation.dot(&self.w2) + &self.b2;

        // Cache values
        self.input = Some(input.clone());
        self.hidden_pre_activation = Some(hidden_pre_activation);
        self.hidden_post_activation = Some(hidden_post_activation);

        output
    }

    fn parameters(&self) -> usize {
        self.b1.len() + self.b2.len() + self.w1.len() + self.w2.len()
    }

    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.optimizer_w1.set_weight_decay(weight_decay);
        self.optimizer_b1.set_weight_decay(weight_decay);
        self.optimizer_w2.set_weight_decay(weight_decay);
        self.optimizer_b2.set_weight_decay(weight_decay);
    }
}
