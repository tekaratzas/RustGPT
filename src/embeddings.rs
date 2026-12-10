use ndarray::{Array2, s};
use rand_distr::{Distribution, Normal};

use crate::{
    EMBEDDING_DIM, MAX_SEQ_LEN,
    adam::Adam,
    llm::{EmbeddingCheckpoint, Layer, LayerCheckpoint, WeightMatrix},
    vocab::Vocab,
};

/// Maps token IDs to vectors and adds vectors that identify token positions.
/// The result is a sequence of feature vectors that transformer layers can process.
pub struct Embeddings {
    /// Learned lookup table shaped `[vocabulary_size, embedding_dim]`.
    pub token_embeddings: Array2<f32>,
    /// Position vectors shaped `[maximum_sequence_length, embedding_dim]`.
    pub positional_embeddings: Array2<f32>,
    /// Token IDs retained so backward can update the rows used during forward.
    pub cached_input: Option<Array2<f32>>,
    /// Adam state for the learned token lookup table.
    pub token_optimizer: Adam,
    /// Adam state for the positional vectors.
    pub positional_optimizer: Adam,
}

impl Default for Embeddings {
    /// Builds embedding tables and optimizers for the built-in vocabulary.
    fn default() -> Self {
        Self {
            token_embeddings: Self::init_embeddings(Vocab::default_words().len(), EMBEDDING_DIM),
            positional_embeddings: Self::init_positional_embeddings(MAX_SEQ_LEN, EMBEDDING_DIM),
            cached_input: None,
            token_optimizer: Adam::new((Vocab::default_words().len(), EMBEDDING_DIM)),
            positional_optimizer: Adam::new((MAX_SEQ_LEN, EMBEDDING_DIM)),
        }
    }
}

impl Embeddings {
    /// Creates tables for `vocab`; token and position table shapes are
    /// `[vocabulary_size, embedding_dim]` and `[maximum_sequence_length, embedding_dim]`.
    pub fn new(vocab: Vocab) -> Self {
        Self {
            token_embeddings: Self::init_embeddings(vocab.words.len(), EMBEDDING_DIM),
            positional_embeddings: Self::init_positional_embeddings(MAX_SEQ_LEN, EMBEDDING_DIM),
            cached_input: None,
            token_optimizer: Adam::new((vocab.words.len(), EMBEDDING_DIM)),
            positional_optimizer: Adam::new((MAX_SEQ_LEN, EMBEDDING_DIM)),
        }
    }

    /// Initializes a token lookup table of shape `[vocab_size, embedding_dim]`.
    fn init_embeddings(vocab_size: usize, embedding_dim: usize) -> Array2<f32> {
        let mut rng = rand::rng();
        let normal = Normal::new(0.0, 0.02).unwrap(); // Increased for better learning
        Array2::from_shape_fn((vocab_size, embedding_dim), |_| normal.sample(&mut rng))
    }

    /// Builds sinusoidal position vectors of shape `[max_seq_len, embedding_dim]`,
    /// allowing identical tokens at different sequence locations to be distinguished.
    fn init_positional_embeddings(max_seq_len: usize, embedding_dim: usize) -> Array2<f32> {
        Array2::from_shape_fn((max_seq_len, embedding_dim), |(position, dimension)| {
            // Neighboring dimensions share a frequency and alternate sine/cosine.
            let pair = dimension / 2;
            let exponent = 2.0 * pair as f32 / embedding_dim as f32;
            let angle = position as f32 / 10_000_f32.powf(exponent);
            if dimension % 2 == 0 {
                angle.sin()
            } else {
                angle.cos()
            }
        })
    }

    /// Looks up one vector per ID, returning `[token_count, embedding_dim]`;
    /// an ID outside the table leaves its corresponding output row as zeros.
    fn get_token_embeddings(embeddings: &Array2<f32>, token_ids: &[usize]) -> Array2<f32> {
        let mut token_embeds = Array2::<f32>::zeros((token_ids.len(), embeddings.ncols()));
        for (i, &token_id) in token_ids.iter().enumerate() {
            if token_id < embeddings.nrows() {
                token_embeds.row_mut(i).assign(&embeddings.row(token_id));
            }
        }
        token_embeds
    }

    /// Selects the first positions, returning `[min(seq_len, table_length), embedding_dim]`.
    fn get_positional_embeddings(
        positional_encodings: &Array2<f32>,
        seq_len: usize,
    ) -> Array2<f32> {
        let seq_len = seq_len.min(positional_encodings.nrows());
        positional_encodings.slice(s![0..seq_len, ..]).to_owned()
    }

    /// Converts IDs to vectors and adds position vectors element by element.
    /// Input is `sequence_length` IDs; output is `[min(sequence_length, maximum_sequence_length),
    /// embedding_dim]`.
    pub fn embed_tokens(&self, token_ids: &[usize]) -> Array2<f32> {
        let token_embeds = Self::get_token_embeddings(&self.token_embeddings, token_ids);
        let position_embeds =
            Self::get_positional_embeddings(&self.positional_embeddings, token_ids.len());
        token_embeds + position_embeds // Element-wise sum
    }

    /// Converts token and position tables to the serializable checkpoint format.
    pub fn export_checkpoint(&self) -> EmbeddingCheckpoint {
        EmbeddingCheckpoint {
            token_embeddings: WeightMatrix::from_ndarray(&self.token_embeddings),
            positional_embeddings: WeightMatrix::from_ndarray(&self.positional_embeddings),
        }
    }

    /// Replaces both embedding tables from a checkpoint, reporting malformed matrix data.
    pub fn restore_checkpoint(&mut self, checkpoint: &EmbeddingCheckpoint) -> Result<(), String> {
        self.token_embeddings = checkpoint.token_embeddings.to_ndarray()?;
        self.positional_embeddings = checkpoint.positional_embeddings.to_ndarray()?;
        Ok(())
    }
}

impl Layer for Embeddings {
    /// Returns the name used to identify this layer.
    fn layer_type(&self) -> &str {
        "Embeddings"
    }

    /// Converts a `[1, sequence_length]` matrix of numeric IDs into
    /// `[sequence_length, embedding_dim]` vectors and caches the IDs.
    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        // input shape is [1, sequence_length]
        self.cached_input = Some(input.clone());
        let token_ids: Vec<usize> = input.iter().map(|&x| x as usize).collect();
        self.embed_tokens(&token_ids) // shape is [sequence_length, embedding_dim]
    }

    /// Routes `[sequence_length, embedding_dim]` gradients to used token and
    /// position rows, updates the embedding tables, and returns gradients onward.
    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32> {
        let Some(input) = self.cached_input.as_ref() else {
            return grads.clone();
        };
        let token_ids: Vec<usize> = input.iter().map(|&x| x as usize).collect();
        let grads = grads.view();

        let mut token_grads = Array2::zeros(self.token_embeddings.dim());
        let mut positional_grads = Array2::zeros(self.positional_embeddings.dim());

        for (i, &token_id) in token_ids.iter().enumerate() {
            if i >= grads.nrows() {
                break;
            }
            let grad_row = grads.row(i);

            if token_id < self.token_embeddings.nrows() {
                token_grads.row_mut(token_id).scaled_add(1.0, &grad_row);
            }

            if i < self.positional_embeddings.nrows() {
                positional_grads.row_mut(i).scaled_add(1.0, &grad_row);
            }
        }

        self.token_optimizer
            .step(&mut self.token_embeddings, &token_grads, lr);
        self.positional_optimizer
            .step(&mut self.positional_embeddings, &positional_grads, lr);

        grads.to_owned()
    }

    /// Counts trainable values in both embedding tables.
    fn parameters(&self) -> usize {
        self.token_embeddings.len() + self.positional_embeddings.len()
    }

    /// Applies weight decay to both embedding-table optimizers.
    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.token_optimizer.set_weight_decay(weight_decay);
        self.positional_optimizer.set_weight_decay(weight_decay);
    }

    /// Wraps this embedding checkpoint in the general layer format.
    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Ok(LayerCheckpoint::Embeddings(self.export_checkpoint()))
    }

    /// Restores an embedding checkpoint and rejects other layer types.
    fn restore_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        match checkpoint {
            LayerCheckpoint::Embeddings(checkpoint) => self.restore_checkpoint(checkpoint),
            _ => Err("Invalid embedding checkpoint".to_string()),
        }
    }
}
