use ndarray::{Array2, s};
use rand_distr::{Distribution, Normal};

use crate::{
    EMBEDDING_DIM, MAX_SEQ_LEN,
    adam::Adam,
    llm::{EmbeddingCheckpoint, Layer, LayerCheckpoint, WeightMatrix},
    vocab::Vocab,
};

pub struct Embeddings {
    pub token_embeddings: Array2<f32>,
    pub positional_embeddings: Array2<f32>,
    pub cached_input: Option<Array2<f32>>,
    pub token_optimizer: Adam,
    pub positional_optimizer: Adam,
}

impl Default for Embeddings {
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
    pub fn new(vocab: Vocab) -> Self {
        Self {
            token_embeddings: Self::init_embeddings(vocab.words.len(), EMBEDDING_DIM),
            positional_embeddings: Self::init_positional_embeddings(MAX_SEQ_LEN, EMBEDDING_DIM),
            cached_input: None,
            token_optimizer: Adam::new((vocab.words.len(), EMBEDDING_DIM)),
            positional_optimizer: Adam::new((MAX_SEQ_LEN, EMBEDDING_DIM)),
        }
    }

    fn init_embeddings(vocab_size: usize, embedding_dim: usize) -> Array2<f32> {
        let mut rng = rand::rng();
        let normal = Normal::new(0.0, 0.02).unwrap(); // Increased for better learning
        Array2::from_shape_fn((vocab_size, embedding_dim), |_| normal.sample(&mut rng))
    }

    fn init_positional_embeddings(max_seq_len: usize, embedding_dim: usize) -> Array2<f32> {
        Array2::from_shape_fn((max_seq_len, embedding_dim), |(position, dimension)| {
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

    fn get_token_embeddings(embeddings: &Array2<f32>, token_ids: &[usize]) -> Array2<f32> {
        let mut token_embeds = Array2::<f32>::zeros((token_ids.len(), embeddings.ncols()));
        for (i, &token_id) in token_ids.iter().enumerate() {
            if token_id < embeddings.nrows() {
                token_embeds.row_mut(i).assign(&embeddings.row(token_id));
            }
        }
        token_embeds
    }

    fn get_positional_embeddings(
        positional_encodings: &Array2<f32>,
        seq_len: usize,
    ) -> Array2<f32> {
        let seq_len = seq_len.min(positional_encodings.nrows());
        positional_encodings.slice(s![0..seq_len, ..]).to_owned()
    }

    pub fn embed_tokens(&self, token_ids: &[usize]) -> Array2<f32> {
        let token_embeds = Self::get_token_embeddings(&self.token_embeddings, token_ids);
        let position_embeds =
            Self::get_positional_embeddings(&self.positional_embeddings, token_ids.len());
        token_embeds + position_embeds // Element-wise sum
    }

    pub fn export_checkpoint(&self) -> EmbeddingCheckpoint {
        EmbeddingCheckpoint {
            token_embeddings: WeightMatrix::from_ndarray(&self.token_embeddings),
            positional_embeddings: WeightMatrix::from_ndarray(&self.positional_embeddings),
        }
    }

    pub fn restore_checkpoint(&mut self, checkpoint: &EmbeddingCheckpoint) -> Result<(), String> {
        self.token_embeddings = checkpoint.token_embeddings.to_ndarray()?;
        self.positional_embeddings = checkpoint.positional_embeddings.to_ndarray()?;
        Ok(())
    }
}

impl Layer for Embeddings {
    fn layer_type(&self) -> &str {
        "Embeddings"
    }

    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32> {
        // input shape is [1, sequence_length]
        self.cached_input = Some(input.clone());
        let token_ids: Vec<usize> = input.iter().map(|&x| x as usize).collect();
        self.embed_tokens(&token_ids) // shape is [sequence_length, embedding_dim]
    }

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

    fn parameters(&self) -> usize {
        self.token_embeddings.len() + self.positional_embeddings.len()
    }

    fn set_weight_decay(&mut self, weight_decay: f32) {
        self.token_optimizer.set_weight_decay(weight_decay);
        self.positional_optimizer.set_weight_decay(weight_decay);
    }

    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Ok(LayerCheckpoint::Embeddings(self.export_checkpoint()))
    }

    fn restore_checkpoint(&mut self, checkpoint: &LayerCheckpoint) -> Result<(), String> {
        match checkpoint {
            LayerCheckpoint::Embeddings(checkpoint) => self.restore_checkpoint(checkpoint),
            _ => Err("Invalid embedding checkpoint".to_string()),
        }
    }
}
