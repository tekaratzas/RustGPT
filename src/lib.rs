pub mod adam;
pub mod app;
pub mod chat;
pub mod checkpoint;
pub mod dataset_loader;
pub mod embeddings;
pub mod feed_forward;
pub mod layer_norm;
pub mod llm;
pub mod output_projection;
pub mod self_attention;
pub mod serve_api;
pub mod startup_ui;
pub mod transformer;
pub mod vocab;
/// Re-exports dataset types and the text-splitting helper.
// Re-export key structs for easier access
pub use dataset_loader::{Dataset, DatasetType, split_texts};
pub use embeddings::Embeddings;
pub use llm::{
    GenerationConfig, LLM, Layer, LearningRateSchedule, ModelCheckpoint, ModelManifest,
    TrainingConfig, TrainingMetrics, TransformersCheckpoint, VocabularyCheckpoint, WeightMatrix,
};
pub use vocab::Vocab;

// Constants
/// Maximum number of token positions processed in one model sequence.
pub const MAX_SEQ_LEN: usize = 80;
/// Width of each token's learned embedding and model representation.
pub const EMBEDDING_DIM: usize = 128;
/// Width of the transformer's intermediate feed-forward representation.
pub const HIDDEN_DIM: usize = 256;
