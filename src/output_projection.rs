use ndarray::{Array2, Axis};
use rand_distr::{Distribution, Normal};

use crate::{
    adam::Adam,
    llm::{Layer, LayerCheckpoint, OutputProjectionCheckpoint, WeightMatrix},
};

pub struct OutputProjection {
    pub w_out: Array2<f32>, // Weight matrix
    pub b_out: Array2<f32>, // Bias vector
    pub optimizer: Adam,
    pub cached_input: Option<Array2<f32>>,
}

impl OutputProjection {
    /// Initialize output layer with random weights and zero bias
    pub fn new(embedding_dim: usize, vocab_size: usize) -> Self {
        let mut rng = rand::rng();
        // Xavier/He initialization: std = sqrt(2 / fan_in)
        let std = (2.0 / embedding_dim as f32).sqrt();
        let normal = Normal::new(0.0, std).unwrap();

        OutputProjection {
            w_out: Array2::from_shape_fn((embedding_dim, vocab_size), |_| normal.sample(&mut rng)),
            b_out: Array2::zeros((1, vocab_size)),
            optimizer: Adam::new((embedding_dim, vocab_size)),
            cached_input: None,
        }
    }

    pub fn export_checkpoint(&self) -> OutputProjectionCheckpoint {
        OutputProjectionCheckpoint {
            w_out: WeightMatrix::from_ndarray(&self.w_out),
            b_out: WeightMatrix::from_ndarray(&self.b_out),
        }
    }

    pub fn restore_checkpoint(
        &mut self,
        checkpoint: &OutputProjectionCheckpoint,
    ) -> Result<(), String> {
        self.w_out = checkpoint.w_out.to_ndarray()?;
        self.b_out = checkpoint.b_out.to_ndarray()?;
        Ok(())
    }
}

impl Layer for OutputProjection {
    fn layer_type(&self) -> &str {
        "OutputProjection"
    }

    /// Forward pass: project embeddings to vocab logits
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        // input shape is [sequence_length, embedding_dim]
        self.cached_input = Some(input.clone());
        input.dot(&self.w_out) + &self.b_out // shape is [sequence_length, vocab_size]
    }

    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        // grads shape is [sequence_length, vocab_size]
        let Some(input) = self.cached_input.as_ref() else {
            return grads.clone();
        };
        let grad_w_out = input.t().dot(grads);
        let grad_b_out = grads.sum_axis(Axis(0));

        let grad_input = grads.dot(&self.w_out.t());

        self.optimizer.step(&mut self.w_out, &grad_w_out, lr);
        self.b_out -= &(lr * &grad_b_out.insert_axis(Axis(0)));

        grad_input
    }

    fn parameters(&self) -> usize {
        self.w_out.len() + self.b_out.len()
    }

    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.optimizer.set_weight_decay(weight_decay);
    }

    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Ok(LayerCheckpoint::OutputProjection(self.export_checkpoint()))
    }

    fn restore_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        match checkpoint {
            LayerCheckpoint::OutputProjection(checkpoint) => self.restore_checkpoint(checkpoint),
            _ => Err("Invalid output projection checkpoint".to_string()),
        }
    }
}
