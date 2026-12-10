use ndarray::{Array2, Axis};

use crate::{
    adam::Adam,
    llm::{Layer, LayerNormCheckpoint, WeightMatrix},
};

/// Normalizes each token feature vector to help stabilize transformer activations.
pub struct LayerNorm {
    /// Small stability constant used near division by a feature standard deviation.
    epsilon: f32,
    /// Learnable feature scale, initialized to one; shape `[1, embedding_dim]`.
    gamma: Array2<f32>,
    /// Learnable feature offset, initialized to zero; shape `[1, embedding_dim]`.
    beta: Array2<f32>,

    /// Input and row statistics cached for differentiation during backward.
    cached_input: Option<Array2<f32>>,
    /// Per-token feature means saved by normalization.
    cached_mean: Option<Array2<f32>>,
    /// Per-token feature standard deviations saved by normalization.
    cached_std: Option<Array2<f32>>,
    /// Adam state for the learned feature scale.
    optimizer_gamma: Adam,
    /// Adam state for the learned feature offset.
    optimizer_beta: Adam,
}

impl LayerNorm {
    /// Creates scale and offset vectors for `embedding_dim` features.
    pub fn new(embedding_dim: usize) -> Self {
        LayerNorm {
            epsilon: 1e-5,
            gamma: Array2::ones((1, embedding_dim)), // Initialize gamma to 1
            beta: Array2::zeros((1, embedding_dim)), // Initialize beta to 0
            cached_input: None,
            cached_mean: None,
            cached_std: None,
            optimizer_gamma: Adam::new((1, embedding_dim)),
            optimizer_beta: Adam::new((1, embedding_dim)),
        }
    }

    /// Normalizes each row (token) across features, then applies scale and offset.
    /// Input and output have shape `[sequence_length, embedding_dim]`.
    pub fn normalize(&mut self, input: &Array2<f32>) -> Array2<f32> {
        if input.ncols() == 0 || input.nrows() == 0 {
            self.cached_input = Some(input.clone());
            self.cached_mean = Some(Array2::zeros(input.dim()));
            self.cached_std = Some(Array2::zeros(input.dim()));
            return input.clone();
        }
        let mean = input
            .mean_axis(Axis(1))
            .unwrap_or_else(|| ndarray::Array1::zeros(input.nrows()))
            .insert_axis(Axis(1));
        let std = input.std_axis(Axis(1), 0.0).insert_axis(Axis(1));
        self.cached_input = Some(input.clone());
        self.cached_mean = Some(mean.clone());
        self.cached_std = Some(std.clone());
        // Center each token on its feature mean and scale by its standard deviation.
        let normalized = (input - &mean) / (&std + self.epsilon);
        &self.gamma * &normalized + &self.beta
    }

    /// Exports the learned scale and offset for saving the model.
    pub fn export_checkpoint(&self) -> LayerNormCheckpoint {
        LayerNormCheckpoint {
            gamma: WeightMatrix::from_ndarray(&self.gamma),
            beta: WeightMatrix::from_ndarray(&self.beta),
        }
    }

    /// Restores the learnable scale and offset from checkpoint data.
    pub fn restore_checkpoint(&mut self, checkpoint: &LayerNormCheckpoint) -> Result<(), String> {
        self.gamma = checkpoint.gamma.to_ndarray()?;
        self.beta = checkpoint.beta.to_ndarray()?;
        Ok(())
    }
}

impl Layer for LayerNorm {
    /// Returns the name used to identify this layer.
    fn layer_type(&self) -> &str {
        "LayerNorm"
    }

    /// Normalizes input and returns a matrix with the same shape.
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        self.normalize(input)
    }

    /// Differentiates `[sequence_length, embedding_dim]` gradients through
    /// normalization, updates scale and offset, and returns input gradients.
    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        let (Some(input), Some(mean), Some(std)) = (
            self.cached_input.as_ref(),
            self.cached_mean.as_ref(),
            self.cached_std.as_ref(),
        ) else {
            return grads.clone();
        };

        let normalized = (input - mean) / (std + self.epsilon);
        let n_features = input.shape()[1] as f32; // Number of features per token

        // Gradients w.r.t. gamma and beta
        let grad_gamma = (&normalized * grads).sum_axis(Axis(0)).insert_axis(Axis(0));
        let grad_beta = grads.sum_axis(Axis(0)).insert_axis(Axis(0));

        // Gradient w.r.t. normalized values
        let grad_normalized = &self.gamma * grads;

        // LayerNorm backward pass with full chain rule
        let grad_input = {
            // Chain the gradient through variance and mean before combining terms.
            let variance = std * std + self.epsilon;
            let grad_var = (&grad_normalized * &normalized)
                .sum_axis(Axis(1))
                .insert_axis(Axis(1))
                * (-0.5)
                / variance.mapv(|x| x * x.sqrt());
            let grad_mean = grad_normalized.sum_axis(Axis(1)).insert_axis(Axis(1)) * (-1.0)
                / (std + self.epsilon)
                + &grad_var * (input - mean).sum_axis(Axis(1)).insert_axis(Axis(1)) * (-2.0)
                    / n_features;

            &grad_normalized / (std + self.epsilon)
                + &grad_var * 2.0 * (input - mean) / n_features
                + &grad_mean / n_features
        };

        // Update learnable parameters
        self.optimizer_gamma.step(&mut self.gamma, &grad_gamma, lr);
        self.optimizer_beta.step(&mut self.beta, &grad_beta, lr);

        grad_input
    }

    /// Counts the trainable scale and offset entries.
    fn parameters(&self) -> usize {
        self.gamma.len() + self.beta.len()
    }

    /// Applies weight decay to the scale and offset optimizers.
    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.optimizer_gamma.set_weight_decay(weight_decay);
        self.optimizer_beta.set_weight_decay(weight_decay);
    }
}
