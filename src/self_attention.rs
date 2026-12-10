use ndarray::{Array2, Axis, concatenate, s};
use rand_distr::{Distribution, Normal};

use crate::{
    EMBEDDING_DIM,
    adam::Adam,
    llm::{AttentionCheckpoint, Layer, WeightMatrix},
};

/// Lets each token combine information from earlier tokens in the sequence.
/// Queries ask what a token needs, keys describe what tokens offer, and values
/// carry information to combine. Multiple heads learn different relationships in parallel.
pub struct SelfAttention {
    #[allow(dead_code)]
    /// Feature width shared by Q, K, V, and output projections.
    pub embedding_dim: usize,
    /// Number of independent attention patterns computed in parallel.
    pub num_heads: usize,
    /// Features per head (`embedding_dim / num_heads`).
    pub head_dim: usize,
    /// Learned query projection `[embedding_dim, embedding_dim]`.
    w_q: Array2<f32>, // Weight matrices for Q, K, V
    /// Learned key projection `[embedding_dim, embedding_dim]`.
    w_k: Array2<f32>,
    /// Learned value projection `[embedding_dim, embedding_dim]`.
    w_v: Array2<f32>,
    /// Projects concatenated head output back to the embedding width.
    w_o: Array2<f32>,

    /// Input saved so backward can calculate projection gradients.
    cached_input: Option<Array2<f32>>,

    /// Adam state for the query projection.
    optimizer_w_q: Adam,
    /// Adam state for the key projection.
    optimizer_w_k: Adam,
    /// Adam state for the value projection.
    optimizer_w_v: Adam,
    /// Adam state for the output projection.
    optimizer_w_o: Adam,
}

impl Default for SelfAttention {
    /// Creates attention with the default embedding width and four heads.
    fn default() -> Self {
        SelfAttention::new(EMBEDDING_DIM)
    }
}

impl SelfAttention {
    /// Creates randomly initialized attention with four heads. The embedding
    /// width must divide by four; input/output shape is `[sequence_length, embedding_dim]`.
    pub fn new(embedding_dim: usize) -> Self {
        Self::new_with_heads(embedding_dim, 4)
    }

    /// Creates attention with a chosen positive head count that evenly divides
    /// `embedding_dim`; each head gets `embedding_dim / num_heads` features.
    pub fn new_with_heads(embedding_dim: usize, num_heads: usize) -> Self {
        assert!(num_heads > 0, "attention requires at least one head");
        assert_eq!(
            embedding_dim % num_heads,
            0,
            "embedding_dim must divide evenly by num_heads"
        );
        let head_dim = embedding_dim / num_heads;

        let mut rng = rand::rng();
        // Xavier/He initialization: std = sqrt(2 / fan_in)
        let std = (2.0 / embedding_dim as f32).sqrt();
        let normal = Normal::new(0.0, std).unwrap();

        SelfAttention {
            embedding_dim,
            num_heads,
            head_dim,
            w_q: Array2::from_shape_fn((embedding_dim, embedding_dim), |_| normal.sample(&mut rng)),
            w_k: Array2::from_shape_fn((embedding_dim, embedding_dim), |_| normal.sample(&mut rng)),
            w_v: Array2::from_shape_fn((embedding_dim, embedding_dim), |_| normal.sample(&mut rng)),
            w_o: Array2::from_shape_fn((embedding_dim, embedding_dim), |_| normal.sample(&mut rng)),
            cached_input: None,
            optimizer_w_q: Adam::new((embedding_dim, embedding_dim)),
            optimizer_w_k: Adam::new((embedding_dim, embedding_dim)),
            optimizer_w_v: Adam::new((embedding_dim, embedding_dim)),
            optimizer_w_o: Adam::new((embedding_dim, embedding_dim)),
        }
    }

    /// Projects `[sequence_length, embedding_dim]` inputs into same-shaped
    /// query, key, and value matrices.
    fn compute_qkv(&self, input: &Array2<f32>) -> (Array2<f32>, Array2<f32>, Array2<f32>) {
        let q = input.dot(&self.w_q); // Q = X * W_Q
        let k = input.dot(&self.w_k); // K = X * W_K
        let v = input.dot(&self.w_v); // V = X * W_V
        (q, k, v)
    }

    /// Turns each score row into attention probabilities summing to one. For
    /// sequence length `n`, scores and result are `[n, n]`; masked future scores stay zero.
    fn softmax(&self, scores: &Array2<f32>) -> Array2<f32> {
        let mut result = scores.clone();

        // Apply softmax row-wise
        for mut row in result.rows_mut() {
            let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if max_val == f32::NEG_INFINITY {
                continue;
            }
            // Subtracting the maximum preserves softmax ratios while avoiding overflow.
            let exp_values: Vec<f32> = row.iter().map(|&x| (x - max_val).exp()).collect();
            let sum_exp: f32 = exp_values.iter().sum();
            if sum_exp == 0.0 {
                continue;
            }
            for (i, &exp_val) in exp_values.iter().enumerate() {
                row[i] = exp_val / sum_exp;
            }
        }

        result
    }

    /// Applies the softmax Jacobian to gradients row by row. Inputs and result
    /// are `[sequence_length, sequence_length]` attention-probability matrices.
    fn softmax_backward(
        softmax_output: &Array2<f32>, // [sequence_length, sequence_length]
        grad_output: &Array2<f32>,    // [sequence_length, sequence_length]
    ) -> Array2<f32> {
        let mut grad_input = softmax_output.clone(); // to hold the result

        for ((mut grad_row, softmax_row), grad_out_row) in grad_input
            .outer_iter_mut()
            .zip(softmax_output.outer_iter())
            .zip(grad_output.outer_iter())
        {
            // Shared row-wise term in the derivative of softmax: sum(y * incoming_gradient).
            let dot = softmax_row
                .iter()
                .zip(grad_out_row.iter())
                .map(|(&y_i, &dy_i)| y_i * dy_i)
                .sum::<f32>();

            for ((g, &y_i), &dy_i) in grad_row
                .iter_mut()
                .zip(softmax_row.iter())
                .zip(grad_out_row.iter())
            {
                *g = y_i * (dy_i - dot);
            }
        }

        grad_input
    }

    /// Exports the head count and four learned attention matrices.
    pub fn export_checkpoint(&self) -> AttentionCheckpoint {
        AttentionCheckpoint {
            num_heads: self.num_heads,
            w_q: WeightMatrix::from_ndarray(&self.w_q),
            w_k: WeightMatrix::from_ndarray(&self.w_k),
            w_v: WeightMatrix::from_ndarray(&self.w_v),
            w_o: WeightMatrix::from_ndarray(&self.w_o),
        }
    }

    /// Restores attention matrices, failing if the saved head count differs.
    pub fn restore_checkpoint(&mut self, checkpoint: &AttentionCheckpoint) -> Result<(), String> {
        if checkpoint.num_heads != self.num_heads {
            return Err("Attention head count mismatch".to_string());
        }
        self.w_q = checkpoint.w_q.to_ndarray()?;
        self.w_k = checkpoint.w_k.to_ndarray()?;
        self.w_v = checkpoint.w_v.to_ndarray()?;
        self.w_o = checkpoint.w_o.to_ndarray()?;
        Ok(())
    }
}

impl Layer for SelfAttention {
    /// Returns the name used to identify this layer.
    fn layer_type(&self) -> &str {
        "SelfAttention"
    }

    /// Computes causal multi-head attention for `[sequence_length, embedding_dim]`
    /// input and returns the same shape. The causal mask prevents a token from
    /// using information from any future position.
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        self.cached_input = Some(input.clone());
        let (q, k, v) = self.compute_qkv(input);
        let scale = (self.head_dim as f32).sqrt();
        let mut contexts: Vec<Array2<f32>> = Vec::with_capacity(self.num_heads);

        for head in 0..self.num_heads {
            let start = head * self.head_dim;
            let end = start + self.head_dim;
            let q_head = q.slice(s![.., start..end]).to_owned();
            let k_head = k.slice(s![.., start..end]).to_owned();
            let v_head = v.slice(s![.., start..end]).to_owned();

            // Scaling controls score magnitudes as head feature width increases.
            let mut scores = q_head.dot(&k_head.t()) / scale;
            for i in 0..scores.nrows() {
                for j in (i + 1)..scores.ncols() {
                    // Softmax turns this future-token score into zero attention.
                    scores[[i, j]] = f32::NEG_INFINITY;
                }
            }
            let weights = self.softmax(&scores);
            contexts.push(weights.dot(&v_head));
        }

        let mut concatenated = contexts.remove(0);
        for context in contexts {
            concatenated = concatenate![Axis(1), concatenated, context];
        }
        concatenated.dot(&self.w_o)
    }

    /// Backpropagates through attention and updates Q, K, V, and output weights.
    /// Input and returned gradients are `[sequence_length, embedding_dim]`.
    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        let Some(input) = self.cached_input.as_ref() else {
            return grads.clone();
        };

        let q = input.dot(&self.w_q);
        let k = input.dot(&self.w_k);
        let v = input.dot(&self.w_v);
        let scale = (self.head_dim as f32).sqrt();

        let mut concatenated_context = Array2::zeros((input.nrows(), self.embedding_dim));
        let mut grad_q = Array2::zeros(q.dim());
        let mut grad_k = Array2::zeros(k.dim());
        let mut grad_v = Array2::zeros(v.dim());
        let grad_concat = grads.dot(&self.w_o.t());

        for head in 0..self.num_heads {
            let start = head * self.head_dim;
            let end = start + self.head_dim;

            let q_head = q.slice(s![.., start..end]).to_owned();
            let k_head = k.slice(s![.., start..end]).to_owned();
            let v_head = v.slice(s![.., start..end]).to_owned();

            let mut scores = q_head.dot(&k_head.t()) / scale;
            for i in 0..scores.nrows() {
                for j in (i + 1)..scores.ncols() {
                    scores[[i, j]] = f32::NEG_INFINITY;
                }
            }
            let weights = self.softmax(&scores);
            let context = weights.dot(&v_head);
            concatenated_context
                .slice_mut(s![.., start..end])
                .assign(&context);

            let grad_context = grad_concat.slice(s![.., start..end]).to_owned();
            let grad_weights = grad_context.dot(&v_head.t());
            let grad_scores = SelfAttention::softmax_backward(&weights, &grad_weights);

            let grad_q_head = grad_scores.dot(&k_head) / scale;
            let grad_k_head = grad_scores.t().dot(&q_head) / scale;
            let grad_v_head = weights.t().dot(&grad_context);

            grad_q.slice_mut(s![.., start..end]).assign(&grad_q_head);
            grad_k.slice_mut(s![.., start..end]).assign(&grad_k_head);
            grad_v.slice_mut(s![.., start..end]).assign(&grad_v_head);
        }

        let grad_w_o = concatenated_context.t().dot(grads);
        let grad_w_q = input.t().dot(&grad_q);
        let grad_w_k = input.t().dot(&grad_k);
        let grad_w_v = input.t().dot(&grad_v);

        let grad_input =
            grad_q.dot(&self.w_q.t()) + grad_k.dot(&self.w_k.t()) + grad_v.dot(&self.w_v.t());

        self.optimizer_w_q.step(&mut self.w_q, &grad_w_q, lr);
        self.optimizer_w_k.step(&mut self.w_k, &grad_w_k, lr);
        self.optimizer_w_v.step(&mut self.w_v, &grad_w_v, lr);
        self.optimizer_w_o.step(&mut self.w_o, &grad_w_o, lr);

        grad_input
    }

    /// Counts trainable entries in the four attention projection matrices.
    fn parameters(&self) -> usize {
        self.w_k.len() + self.w_q.len() + self.w_v.len() + self.w_o.len()
    }

    /// Applies weight decay to all four attention projection optimizers.
    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.optimizer_w_q.set_weight_decay(weight_decay);
        self.optimizer_w_k.set_weight_decay(weight_decay);
        self.optimizer_w_v.set_weight_decay(weight_decay);
        self.optimizer_w_o.set_weight_decay(weight_decay);
    }
}
