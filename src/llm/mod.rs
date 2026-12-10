use ndarray::Array2;

use crate::{
    EMBEDDING_DIM, Embeddings, HIDDEN_DIM, Vocab, output_projection::OutputProjection,
    transformer::TransformerBlock,
};

mod generation;
mod persistence;
mod training;

pub use generation::GenerationConfig;
pub use persistence::{
    AttentionCheckpoint, EmbeddingCheckpoint, FeedForwardCheckpoint, LayerCheckpoint,
    LayerNormCheckpoint, ModelCheckpoint, ModelManifest, OutputProjectionCheckpoint,
    TransformerCheckpoint, TransformersCheckpoint, VocabularyCheckpoint, WeightMatrix,
};
pub use training::{LearningRateSchedule, TrainingConfig, TrainingMetrics};

/// A stage in the language model that transforms token representations.
///
/// Layers form a pipeline: embeddings turn token IDs into vectors, transformer
/// layers mix information across positions, and the output projection produces
/// one logit per possible next token. Training runs the pipeline forward, then
/// sends gradients backward through it.
pub trait Layer {
    /// Returns a short human-readable name used to describe this layer.
    fn layer_type(&self) -> &str;

    /// Transforms sequence representations into the next layer's input.
    /// Rows represent token positions and columns represent features; the final
    /// model layer typically returns next-token logits.
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32>;

    /// Propagates output gradients backward and updates this layer's parameters.
    /// `grads` describes how changing each output would affect the loss, and `lr`
    /// controls update size. Returns the gradient with respect to the input.
    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32>;

    /// Returns the number of trainable scalar values held by this layer.
    fn parameters(&self) -> usize;

    /// Sets the regularization strength used to discourage overly large weights.
    fn set_weight_decay(&mut self, _weight_decay: f32) {}

    /// Exports learned parameters for saving a model checkpoint.
    /// Layers without checkpoint support return an error by default.
    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Err(format!(
            "Checkpoint export unsupported by {}",
            self.layer_type()
        ))
    }

    #[allow(dead_code)]
    /// Restores learned parameters from a checkpoint of the matching layer type.
    /// Layers without checkpoint support return an error by default.
    fn restore_checkpoint(&mut self, _checkpoint: &LayerCheckpoint) -> Result<(), String> {
        Err(format!(
            "Checkpoint restore unsupported by {}",
            self.layer_type()
        ))
    }
}

#[allow(clippy::upper_case_acronyms)]
/// A complete language model: vocabulary plus a sequence of neural-network layers.
pub struct LLM {
    /// Maps between words/tokens and their integer IDs used by the network.
    pub vocab: Vocab,
    /// Ordered computation stages, from token embeddings to output logits.
    pub network: Vec<Box<dyn Layer>>,
}

impl Default for LLM {
    /// Builds a small default model with embeddings, one transformer block, and an output layer.
    fn default() -> Self {
        let transformer_block = TransformerBlock::new(EMBEDDING_DIM, HIDDEN_DIM);
        let output_projection = OutputProjection::new(EMBEDDING_DIM, Vocab::default_words().len());
        Self {
            vocab: Vocab::default(),
            network: vec![
                Box::new(Embeddings::default()),
                Box::new(transformer_block),
                Box::new(output_projection),
            ],
        }
    }
}

impl LLM {
    /// Combines a vocabulary with caller-provided neural-network layers.
    ///
    /// `vocab` defines token IDs and `network` determines how token vectors are
    /// transformed into next-token scores.
    pub fn new(vocab: Vocab, network: Vec<Box<dyn Layer>>) -> Self {
        Self { vocab, network }
    }
}

impl LLM {
    /// Returns the layer names in execution order, joined for display.
    pub fn network_description(&self) -> String {
        self.network
            .iter()
            .map(|layer| layer.layer_type())
            .collect::<Vec<&str>>()
            .join(", ")
    }

    /// Counts all trainable scalar parameters across every layer.
    pub fn total_parameters(&self) -> usize {
        // Sum the parameters across all layers in the network
        self.network
            .iter()
            .map(|layer| layer.parameters())
            .sum::<usize>()
    }

    /// Splits text into vocabulary token IDs, separating ASCII punctuation.
    /// Unknown pieces are skipped because this vocabulary has no matching ID;
    /// returned IDs are what the embedding layer consumes.
    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let mut tokens = Vec::new();
        for word in text.split_whitespace() {
            if word == "</s>" {
                if let Some(token_id) = self.vocab.encode(word) {
                    tokens.push(token_id);
                }
                continue;
            }

            let mut current_word = String::new();
            for c in word.chars() {
                if c.is_ascii_punctuation() {
                    if !current_word.is_empty() {
                        if let Some(token_id) = self.vocab.encode(&current_word) {
                            tokens.push(token_id);
                        }
                        current_word.clear();
                    }
                    if let Some(token_id) = self.vocab.encode(&c.to_string()) {
                        tokens.push(token_id);
                    }
                } else {
                    current_word.push(c);
                }
            }
            if !current_word.is_empty()
                && let Some(token_id) = self.vocab.encode(&current_word)
            {
                tokens.push(token_id);
            }
        }
        tokens
    }
}
