use bincode::Options;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use super::*;
use crate::{
    EMBEDDING_DIM, Embeddings, HIDDEN_DIM, MAX_SEQ_LEN, Vocab, output_projection::OutputProjection,
    transformer::TransformerBlock,
};

impl LLM {
    /// Takes the model by shared reference and returns its serializable snapshot.
    /// The vocabulary, architecture, and layer weights can later reconstruct the model.
    pub fn export_checkpoint(&self) -> Result<ModelCheckpoint, String> {
        let mut embeddings = None;
        let mut transformers = Vec::new();
        let mut output_projection = None;

        for layer in &self.network {
            match layer.export_checkpoint()? {
                LayerCheckpoint::Embeddings(checkpoint) => embeddings = Some(checkpoint),
                LayerCheckpoint::Transformer(checkpoint) => transformers.push(checkpoint),
                LayerCheckpoint::OutputProjection(checkpoint) => {
                    output_projection = Some(checkpoint)
                }
            }
        }

        Ok(ModelCheckpoint {
            format_version: 1,
            vocab_words: self.vocab.words.clone(),
            embedding_dim: EMBEDDING_DIM,
            hidden_dim: HIDDEN_DIM,
            max_seq_len: MAX_SEQ_LEN,
            num_heads: transformers
                .first()
                .map(|transformer| transformer.attention.num_heads)
                .unwrap_or(4),
            embeddings: embeddings.ok_or("Checkpoint has no embeddings layer")?,
            transformers,
            output_projection: output_projection
                .ok_or("Checkpoint has no output projection layer")?,
        })
    }

    /// Takes an output path and writes model weights as one JSON or split JSON files.
    /// An error is returned if serialization, directory creation, or writing fails.
    pub fn save_checkpoint(&self, path: &std::path::Path) -> Result<(), String> {
        let checkpoint = self.export_checkpoint()?;

        let is_json_file = !path.is_dir()
            && path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));

        if is_json_file {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("Failed to create model directory: {error}"))?;
            }
            let json = serde_json::to_vec_pretty(&checkpoint)
                .map_err(|error| format!("Failed to serialize model: {error}"))?;
            return std::fs::write(path, json)
                .map_err(|error| format!("Failed to save model: {error}"));
        }

        std::fs::create_dir_all(path)
            .map_err(|error| format!("Failed to create model directory: {error}"))?;

        let manifest = ModelManifest {
            format_version: 2,
            vocab_size: checkpoint.vocab_words.len(),
            embedding_dim: checkpoint.embedding_dim,
            hidden_dim: checkpoint.hidden_dim,
            max_seq_len: checkpoint.max_seq_len,
            num_heads: checkpoint.num_heads,
            transformer_count: checkpoint.transformers.len(),
        };
        let vocabulary = VocabularyCheckpoint {
            words: checkpoint.vocab_words.clone(),
        };
        let transformers = TransformersCheckpoint {
            transformers: checkpoint.transformers.clone(),
        };

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|error| format!("Failed to serialize manifest.json: {error}"))?;
        let vocabulary_json = serde_json::to_vec_pretty(&vocabulary)
            .map_err(|error| format!("Failed to serialize vocabulary.json: {error}"))?;
        let embeddings_json = serde_json::to_vec_pretty(&checkpoint.embeddings)
            .map_err(|error| format!("Failed to serialize embeddings.json: {error}"))?;
        let transformers_json = serde_json::to_vec_pretty(&transformers)
            .map_err(|error| format!("Failed to serialize transformers.json: {error}"))?;
        let output_json = serde_json::to_vec_pretty(&checkpoint.output_projection)
            .map_err(|error| format!("Failed to serialize output_projection.json: {error}"))?;

        std::fs::write(path.join("manifest.json"), manifest_json)
            .map_err(|error| format!("Failed to save manifest.json: {error}"))?;
        std::fs::write(path.join("vocabulary.json"), vocabulary_json)
            .map_err(|error| format!("Failed to save vocabulary.json: {error}"))?;
        std::fs::write(path.join("embeddings.json"), embeddings_json)
            .map_err(|error| format!("Failed to save embeddings.json: {error}"))?;
        std::fs::write(path.join("transformers.json"), transformers_json)
            .map_err(|error| format!("Failed to save transformers.json: {error}"))?;
        std::fs::write(path.join("output_projection.json"), output_json)
            .map_err(|error| format!("Failed to save output_projection.json: {error}"))
    }

    /// Takes a new output path and chat examples, then writes a binary model snapshot.
    /// Returns an error if serialization or writing fails. A header identifies the
    /// checkpoint format when loading; the destination must not already exist.
    pub fn save_binary_checkpoint(
        &self,
        path: &std::path::Path,
        chat_examples: &[String],
    ) -> Result<(), String> {
        let bundle = BinaryCheckpoint {
            model: self.export_checkpoint()?,
            chat_examples: chat_examples.to_vec(),
        };
        let data = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BINARY_CHECKPOINT_BYTES)
            .serialize(&bundle)
            .map_err(|error| format!("Failed to serialize binary checkpoint: {error}"))?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| format!("Failed to create binary checkpoint: {error}"))?;
        use std::io::Write;
        file.write_all(BINARY_CHECKPOINT_MAGIC)
            .and_then(|_| file.write_all(&data))
            .map_err(|error| format!("Failed to write binary checkpoint: {error}"))
    }

    #[allow(dead_code)]
    /// Takes a checkpoint path and returns the reconstructed model or an error.
    /// Supports binary, split-JSON, and legacy single-JSON formats; bundled chat
    /// examples are ignored.
    pub fn load_checkpoint(path: &std::path::Path) -> Result<Self, String> {
        Self::load_checkpoint_with_chat_examples(path).map(|(model, _)| model)
    }

    /// Takes a checkpoint file or directory and returns the model plus optional chat examples.
    /// Invalid formats, files, or layer weights are reported as errors.
    pub fn load_checkpoint_with_chat_examples(
        path: &std::path::Path,
    ) -> Result<(Self, Option<Vec<String>>), String> {
        let binary_path = if path.is_dir() {
            path.join("model.bin")
        } else {
            path.to_path_buf()
        };
        let is_binary = if path.is_dir() {
            match std::fs::symlink_metadata(&binary_path) {
                Ok(_) => true,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => return Err(format!("Failed to inspect binary checkpoint: {error}")),
            }
        } else {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("bin"))
        };
        let (checkpoint, chat_examples) = if is_binary {
            let bytes = std::fs::read(&binary_path)
                .map_err(|error| format!("Failed to read binary checkpoint: {error}"))?;
            let data = bytes
                .strip_prefix(BINARY_CHECKPOINT_MAGIC)
                .ok_or("Invalid or unsupported binary checkpoint header")?;
            let bundle: BinaryCheckpoint = bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(MAX_BINARY_CHECKPOINT_BYTES)
                .reject_trailing_bytes()
                .deserialize(data)
                .map_err(|error| format!("Failed to parse binary checkpoint: {error}"))?;
            (bundle.model, Some(bundle.chat_examples))
        } else if path.is_dir() || path.join("manifest.json").is_file() {
            let read_json = |name: &str| -> Result<Vec<u8>, String> {
                std::fs::read(path.join(name))
                    .map_err(|error| format!("Failed to read {name}: {error}"))
            };

            let manifest: ModelManifest = serde_json::from_slice(&read_json("manifest.json")?)
                .map_err(|error| format!("Failed to parse manifest.json: {error}"))?;
            if manifest.format_version != 2 {
                return Err(format!(
                    "Unsupported split checkpoint format {}",
                    manifest.format_version
                ));
            }

            let vocabulary: VocabularyCheckpoint =
                serde_json::from_slice(&read_json("vocabulary.json")?)
                    .map_err(|error| format!("Failed to parse vocabulary.json: {error}"))?;
            let embeddings: EmbeddingCheckpoint =
                serde_json::from_slice(&read_json("embeddings.json")?)
                    .map_err(|error| format!("Failed to parse embeddings.json: {error}"))?;
            let transformers: TransformersCheckpoint =
                serde_json::from_slice(&read_json("transformers.json")?)
                    .map_err(|error| format!("Failed to parse transformers.json: {error}"))?;
            let output_projection: OutputProjectionCheckpoint =
                serde_json::from_slice(&read_json("output_projection.json")?)
                    .map_err(|error| format!("Failed to parse output_projection.json: {error}"))?;

            (
                ModelCheckpoint {
                    format_version: 1,
                    vocab_words: vocabulary.words,
                    embedding_dim: manifest.embedding_dim,
                    hidden_dim: manifest.hidden_dim,
                    max_seq_len: manifest.max_seq_len,
                    num_heads: manifest.num_heads,
                    embeddings,
                    transformers: transformers.transformers,
                    output_projection,
                },
                None,
            )
        } else {
            let json = std::fs::read(path)
                .map_err(|error| format!("Failed to read model checkpoint: {error}"))?;
            let checkpoint: ModelCheckpoint = serde_json::from_slice(&json)
                .map_err(|error| format!("Failed to parse model checkpoint: {error}"))?;

            if checkpoint.format_version != 1 {
                return Err(format!(
                    "Unsupported checkpoint format {}",
                    checkpoint.format_version
                ));
            }
            (checkpoint, None)
        };

        if checkpoint.format_version != 1 {
            return Err(format!(
                "Unsupported checkpoint format {}",
                checkpoint.format_version
            ));
        }

        let vocab_words_refs: Vec<&str> = checkpoint
            .vocab_words
            .iter()
            .map(|word| word.as_str())
            .collect();
        let vocab = Vocab::new(vocab_words_refs);

        let mut embeddings = Embeddings::new(vocab.clone());
        embeddings.restore_checkpoint(&checkpoint.embeddings)?;

        let mut network: Vec<Box<dyn Layer>> = vec![Box::new(embeddings)];
        for transformer_checkpoint in &checkpoint.transformers {
            let mut transformer = TransformerBlock::new_with_heads(
                checkpoint.embedding_dim,
                checkpoint.hidden_dim,
                checkpoint.num_heads,
            );
            transformer.restore_checkpoint(transformer_checkpoint)?;
            network.push(Box::new(transformer));
        }

        let mut output_projection =
            OutputProjection::new(checkpoint.embedding_dim, checkpoint.vocab_words.len());
        output_projection.restore_checkpoint(&checkpoint.output_projection)?;
        network.push(Box::new(output_projection));

        Ok((Self { vocab, network }, chat_examples))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Stores a matrix shape and its row-major values in a serialization-friendly form.
pub struct WeightMatrix {
    /// Number of rows in the original matrix.
    pub rows: usize,
    /// Number of columns in the original matrix.
    pub cols: usize,
    /// Scalar weight values in iteration (row-major) order.
    pub values: Vec<f32>,
}

impl WeightMatrix {
    /// Copies an ndarray matrix into a serializable shape-and-values representation.
    pub fn from_ndarray(matrix: &Array2<f32>) -> Self {
        Self {
            rows: matrix.nrows(),
            cols: matrix.ncols(),
            values: matrix.iter().copied().collect(),
        }
    }

    /// Rebuilds the ndarray, returning an error if shape and values disagree.
    pub fn to_ndarray(&self) -> Result<Array2<f32>, String> {
        Array2::from_shape_vec((self.rows, self.cols), self.values.clone())
            .map_err(|error| format!("Invalid checkpoint weight shape: {error}"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved lookup tables representing token identity and sequence position.
pub struct EmbeddingCheckpoint {
    /// Learned vector for each vocabulary token ID.
    pub token_embeddings: WeightMatrix,
    /// Learned vector added according to each token's sequence position.
    pub positional_embeddings: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved weights for self-attention, which lets each token use context from others.
pub struct AttentionCheckpoint {
    /// Number of parallel attention heads.
    pub num_heads: usize,
    /// Query projection: what each position is looking for.
    pub w_q: WeightMatrix,
    /// Key projection: what each position offers for matching.
    pub w_k: WeightMatrix,
    /// Value projection: information mixed according to attention scores.
    pub w_v: WeightMatrix,
    /// Output projection combining the attention-head results.
    pub w_o: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved weights and biases for a transform that processes each token's features.
pub struct FeedForwardCheckpoint {
    /// First projection into the wider hidden feature space.
    pub w1: WeightMatrix,
    /// Bias added by the first projection.
    pub b1: WeightMatrix,
    /// Projection from hidden features back to the model width.
    pub w2: WeightMatrix,
    /// Bias added by the second projection.
    pub b2: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved scale and shift parameters for layer normalization.
pub struct LayerNormCheckpoint {
    /// Learned multiplier applied to normalized features.
    pub gamma: WeightMatrix,
    /// Learned offset added to normalized features.
    pub beta: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved parameters for one transformer block.
pub struct TransformerCheckpoint {
    /// Self-attention sublayer that mixes information across sequence positions.
    pub attention: AttentionCheckpoint,
    /// Feed-forward sublayer that transforms each position's features.
    pub feed_forward: FeedForwardCheckpoint,
    /// Normalization parameters associated with the attention sublayer.
    pub norm1: LayerNormCheckpoint,
    /// Normalization parameters associated with the feed-forward sublayer.
    pub norm2: LayerNormCheckpoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Saved final projection that converts model features into vocabulary logits.
pub struct OutputProjectionCheckpoint {
    /// Learned projection from model features to one score per token.
    pub w_out: WeightMatrix,
    /// Per-token bias added to the output logits.
    pub b_out: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
/// Tagged checkpoint data for a supported kind of model layer.
pub enum LayerCheckpoint {
    /// Token and position embedding weights.
    Embeddings(EmbeddingCheckpoint),
    /// Weights for one transformer block.
    Transformer(TransformerCheckpoint),
    /// Weights that map final features to next-token logits.
    OutputProjection(OutputProjectionCheckpoint),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Metadata describing the architecture and version of split checkpoint files.
pub struct ModelManifest {
    /// Version of the split-file format.
    pub format_version: u32,
    /// Number of token IDs in the vocabulary.
    pub vocab_size: usize,
    /// Width of each token representation.
    pub embedding_dim: usize,
    /// Width of the transformer's inner feed-forward representation.
    pub hidden_dim: usize,
    /// Maximum sequence length supported by the model.
    pub max_seq_len: usize,
    /// Number of attention heads in each transformer block.
    pub num_heads: usize,
    /// Number of transformer blocks saved with embeddings and output weights.
    pub transformer_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Vocabulary strings in the token-ID order expected by the saved weights.
pub struct VocabularyCheckpoint {
    /// Word at each token ID; ordering must match embedding and output dimensions.
    pub words: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Collection of transformer blocks saved in model execution order.
pub struct TransformersCheckpoint {
    /// Parameters for each block, from the first block to the last.
    pub transformers: Vec<TransformerCheckpoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Complete portable snapshot of the architecture, vocabulary, and learned weights.
pub struct ModelCheckpoint {
    /// Version of this complete checkpoint structure.
    pub format_version: u32,
    /// Vocabulary words in token-ID order.
    pub vocab_words: Vec<String>,
    /// Width of token and hidden representations.
    pub embedding_dim: usize,
    /// Width of the transformer's inner feed-forward representation.
    pub hidden_dim: usize,
    /// Maximum sequence length supported by the model.
    pub max_seq_len: usize,
    /// Number of attention heads in each transformer block.
    pub num_heads: usize,
    /// Token and positional embedding tables.
    pub embeddings: EmbeddingCheckpoint,
    /// Transformer blocks in the order they are applied.
    pub transformers: Vec<TransformerCheckpoint>,
    /// Final weights that produce one logit for each vocabulary token.
    pub output_projection: OutputProjectionCheckpoint,
}

/// Header bytes used to identify this binary checkpoint format.
const BINARY_CHECKPOINT_MAGIC: &[u8] = b"RUSTGPT\x01";
/// Maximum accepted serialized binary checkpoint size (one GiB).
const MAX_BINARY_CHECKPOINT_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
/// Internal bundle that stores model weights together with example chat text.
struct BinaryCheckpoint {
    /// Reconstructable model architecture, vocabulary, and learned parameters.
    model: ModelCheckpoint,
    /// Chat examples saved for reuse by the application.
    chat_examples: Vec<String>,
}
