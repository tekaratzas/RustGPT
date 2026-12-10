use ndarray::Array2;

use crate::{
    feed_forward::FeedForward,
    layer_norm::LayerNorm,
    llm::{Layer, LayerCheckpoint, TransformerCheckpoint},
    self_attention::SelfAttention,
};
/// One transformer layer: normalized attention and an MLP, each with a skip path.
/// Residual connections add each sublayer input back to its output, helping
/// information and gradients travel through a deep stack of blocks.
pub struct TransformerBlock {
    /// Multi-head self-attention mixes information between visible token positions.
    attention: SelfAttention,
    /// Per-token MLP transforms features after attention has mixed context.
    feed_forward: FeedForward,
    /// Normalizes block input before attention (pre-normalization).
    norm1: LayerNorm, // After attention
    /// Normalizes the attention residual before the feed-forward sublayer.
    norm2: LayerNorm, // After feed forward
}

impl TransformerBlock {
    /// Builds a block with four attention heads. Input/output shape is
    /// `[sequence_length, embedding_dim]`; `hidden_dim` controls the MLP width.
    pub fn new(embedding_dim: usize, hidden_dim: usize) -> Self {
        TransformerBlock {
            attention: SelfAttention::new(embedding_dim),
            feed_forward: FeedForward::new(embedding_dim, hidden_dim),
            norm1: LayerNorm::new(embedding_dim),
            norm2: LayerNorm::new(embedding_dim),
        }
    }

    /// Builds a block with an explicit head count; `embedding_dim` must divide
    /// evenly by `num_heads`. Input/output shape is `[sequence_length, embedding_dim]`.
    pub fn new_with_heads(embedding_dim: usize, hidden_dim: usize, num_heads: usize) -> Self {
        TransformerBlock {
            attention: SelfAttention::new_with_heads(embedding_dim, num_heads),
            feed_forward: FeedForward::new(embedding_dim, hidden_dim),
            norm1: LayerNorm::new(embedding_dim),
            norm2: LayerNorm::new(embedding_dim),
        }
    }

    /// Exports attention, MLP, and normalization parameters for model saving.
    pub fn export_checkpoint(&self) -> TransformerCheckpoint {
        TransformerCheckpoint {
            attention: self.attention.export_checkpoint(),
            feed_forward: self.feed_forward.export_checkpoint(),
            norm1: self.norm1.export_checkpoint(),
            norm2: self.norm2.export_checkpoint(),
        }
    }

    /// Restores all sublayer parameters from a transformer-block checkpoint.
    pub fn restore_checkpoint(&mut self, checkpoint: &TransformerCheckpoint) -> Result<(), String> {
        self.attention.restore_checkpoint(&checkpoint.attention)?;
        self.feed_forward
            .restore_checkpoint(&checkpoint.feed_forward)?;
        self.norm1.restore_checkpoint(&checkpoint.norm1)?;
        self.norm2.restore_checkpoint(&checkpoint.norm2)?;
        Ok(())
    }
}

impl Layer for TransformerBlock {
    /// Returns the name used to identify this layer.
    fn layer_type(&self) -> &str {
        "TransformerBlock"
    }

    /// Runs pre-normalized attention and MLP with a residual path around each.
    /// Input and output have shape `[sequence_length, embedding_dim]`.
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        let normalized_attention_input = self.norm1.normalize(input);
        let attention_out = self.attention.forward(&normalized_attention_input);
        // Preserve the original representation alongside the attention update.
        let residual_attention = input + &attention_out;

        let normalized_feed_forward_input = self.norm2.normalize(&residual_attention);
        let feed_forward_out = self.feed_forward.forward(&normalized_feed_forward_input);

        &residual_attention + &feed_forward_out
    }

    /// Backpropagates through MLP, normalization, attention, and both residual
    /// paths; returned gradients have the same shape as the input gradients.
    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        let grad_ffn = self.feed_forward.backward(grads, lr);
        let grad_norm2 = self.norm2.backward(&grad_ffn, lr);
        let grad_residual_attention = grads + &grad_norm2;

        let grad_attention = self.attention.backward(&grad_residual_attention, lr);
        let grad_norm1 = self.norm1.backward(&grad_attention, lr);

        &grad_residual_attention + &grad_norm1
    }

    /// Sums trainable parameters across attention, MLP, and both normalizers.
    fn parameters(&self) -> usize {
        self.attention.parameters()
            + self.feed_forward.parameters()
            + self.norm1.parameters()
            + self.norm2.parameters()
    }

    /// Configures weight decay for every trainable sublayer.
    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.attention.set_weight_decay(weight_decay);
        self.feed_forward.set_weight_decay(weight_decay);
        self.norm1.set_weight_decay(weight_decay);
        self.norm2.set_weight_decay(weight_decay);
    }

    /// Wraps this block checkpoint in the general layer format.
    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Ok(LayerCheckpoint::Transformer(self.export_checkpoint()))
    }

    /// Restores a transformer checkpoint and rejects other layer types.
    fn restore_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        match checkpoint {
            LayerCheckpoint::Transformer(checkpoint) => self.restore_checkpoint(checkpoint),
            _ => Err("Invalid transformer checkpoint".to_string()),
        }
    }
}
