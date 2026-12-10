//! Creates and reads model checkpoints without replacing existing model folders.
//!
//! A checkpoint is the saved state needed to use a trained model again. JSON
//! checkpoints store model parts as several readable files and keep chat
//! examples beside them; binary checkpoints package model state and examples
//! into a compact `model.bin`. New checkpoints are created in a fresh directory
//! rather than overwriting an existing one, protecting earlier training runs.

use std::path::{Path, PathBuf};

use crate::{llm::LLM, startup_ui::SaveFormat};

/// Derives the standard `models/model_<training-folder>` destination.
///
/// Naming the model after its dataset makes its origin recognizable and lets
/// the application preserve multiple runs instead of replacing one silently.
pub fn model_path_for_training(training_path: &Path) -> std::io::Result<PathBuf> {
    let resolved_path;
    let name = match training_path.file_name() {
        Some(name) => name,
        None => {
            resolved_path = training_path.canonicalize()?;
            resolved_path.file_name().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Training data path must identify a named directory",
                )
            })?
        }
    };
    let mut model_name = std::ffi::OsString::from("model_");
    model_name.push(name);
    Ok(Path::new("models").join(model_name))
}

/// Returns an error if any file, directory, or symlink already occupies `path`.
///
/// Checking before training avoids spending time on a model that cannot be saved.
pub fn ensure_model_path_available(path: &Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("Model destination already exists: {}", path.display()),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Creates a new checkpoint directory and saves model state and chat examples.
///
/// JSON format uses multiple human-readable model files plus a separate chat
/// example file. Binary format stores the model and examples together in one
/// compact `model.bin` file. The destination must not already exist.
pub fn save_new_checkpoint(
    llm: &LLM,
    path: &Path,
    chat_data: &[String],
    format: SaveFormat,
) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "Model path has no parent")
    })?;
    std::fs::create_dir_all(parent)?;
    std::fs::create_dir(path).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!(
                "Failed to create model directory {}: {error}",
                path.display()
            ),
        )
    })?;
    match format {
        SaveFormat::Json => {
            llm.save_checkpoint(path).map_err(std::io::Error::other)?;
            let json = serde_json::to_vec_pretty(chat_data).map_err(std::io::Error::other)?;
            std::fs::write(path.join("chat_training_data.json"), json)
        }
        SaveFormat::Bin => llm
            .save_binary_checkpoint(&path.join("model.bin"), chat_data)
            .map_err(std::io::Error::other),
    }
}

/// Loads the chat examples that belong to a checkpoint, if they are available.
///
/// New JSON checkpoints include the examples directly; older checkpoints may
/// use the matching training-data folder as a fallback. With no examples, the
/// caller can still answer by generating from the model alone.
pub fn load_checkpoint_chat_examples(checkpoint: &Path) -> std::io::Result<Vec<String>> {
    let saved_examples = checkpoint.join("chat_training_data.json");
    match std::fs::read(&saved_examples) {
        Ok(bytes) => {
            return serde_json::from_slice(&bytes).map_err(|error| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Failed to parse {}: {error}", saved_examples.display()),
                )
            });
        }
        Err(error)
            if error.kind() == std::io::ErrorKind::NotFound
                || error.kind() == std::io::ErrorKind::NotADirectory => {}
        Err(error) => {
            return Err(std::io::Error::new(
                error.kind(),
                format!("Failed to read {}: {error}", saved_examples.display()),
            ));
        }
    }

    let fallback = checkpoint
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("model_"))
        .filter(|name| {
            matches!(
                Path::new(name).components().next(),
                Some(std::path::Component::Normal(_))
            )
        })
        .map(|name| {
            Path::new("data/training-data")
                .join(name)
                .join("chat_training_data.json")
        });
    if let Some(path) = fallback {
        match std::fs::read(&path) {
            Ok(bytes) => {
                let examples = serde_json::from_slice(&bytes).map_err(|error| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Failed to parse {}: {error}", path.display()),
                    )
                })?;
                eprintln!(
                    "Checkpoint has no saved chat examples; assuming matching dataset at {}.",
                    path.display()
                );
                return Ok(examples);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(std::io::Error::new(
                    error.kind(),
                    format!("Failed to read {}: {error}", path.display()),
                ));
            }
        }
    }

    eprintln!(
        "Warning: no chat examples found for {}; responses will use model generation only.",
        checkpoint.display()
    );
    Ok(Vec::new())
}
