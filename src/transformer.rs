use ndarray::Array2;

use crate::{
    feed_forward::FeedForward,
    layer_norm::LayerNorm,
    llm::{Layer, LayerCheckpoint, TransformerCheckpoint},
    self_attention::SelfAttention,
};
pub struct TransformerBlock {
    attention: SelfAttention,
    feed_forward: FeedForward,
    norm1: LayerNorm, // After attention
    norm2: LayerNorm, // After feed forward
}

impl TransformerBlock {
    pub fn new(embedding_dim: usize, hidden_dim: usize) -> Self {
        TransformerBlock {
            attention: SelfAttention::new(embedding_dim),
            feed_forward: FeedForward::new(embedding_dim, hidden_dim),
            norm1: LayerNorm::new(embedding_dim),
            norm2: LayerNorm::new(embedding_dim),
        }
    }

    pub fn new_with_heads(embedding_dim: usize, hidden_dim: usize, num_heads: usize) -> Self {
        TransformerBlock {
            attention: SelfAttention::new_with_heads(embedding_dim, num_heads),
            feed_forward: FeedForward::new(embedding_dim, hidden_dim),
            norm1: LayerNorm::new(embedding_dim),
            norm2: LayerNorm::new(embedding_dim),
        }
    }

    pub fn export_checkpoint(&self) -> TransformerCheckpoint {
        TransformerCheckpoint {
            attention: self.attention.export_checkpoint(),
            feed_forward: self.feed_forward.export_checkpoint(),
            norm1: self.norm1.export_checkpoint(),
            norm2: self.norm2.export_checkpoint(),
        }
    }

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
    fn layer_type(&self) -> &str {
        "TransformerBlock"
    }

    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        let normalized_attention_input = self.norm1.normalize(input);
        let attention_out = self.attention.forward(&normalized_attention_input);
        let residual_attention = input + &attention_out;

        let normalized_feed_forward_input = self.norm2.normalize(&residual_attention);
        let feed_forward_out = self.feed_forward.forward(&normalized_feed_forward_input);

        &residual_attention + &feed_forward_out
    }

    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        let grad_ffn = self.feed_forward.backward(grads, lr);
        let grad_norm2 = self.norm2.backward(&grad_ffn, lr);
        let grad_residual_attention = grads + &grad_norm2;

        let grad_attention = self.attention.backward(&grad_residual_attention, lr);
        let grad_norm1 = self.norm1.backward(&grad_attention, lr);

        &grad_residual_attention + &grad_norm1
    }

    fn parameters(&self) -> usize {
        self.attention.parameters()
            + self.feed_forward.parameters()
            + self.norm1.parameters()
            + self.norm2.parameters()
    }

    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.attention.set_weight_decay(weight_decay);
        self.feed_forward.set_weight_decay(weight_decay);
        self.norm1.set_weight_decay(weight_decay);
        self.norm2.set_weight_decay(weight_decay);
    }

    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Ok(LayerCheckpoint::Transformer(self.export_checkpoint()))
    }

    fn restore_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        match checkpoint {
            LayerCheckpoint::Transformer(checkpoint) => self.restore_checkpoint(checkpoint),
            _ => Err("Invalid transformer checkpoint".to_string()),
        }
    }
}
