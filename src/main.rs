use std::{
    error::Error,
    io::{BufRead, Write},
    path::{Path, PathBuf},
};

use ::llm::{EMBEDDING_DIM, HIDDEN_DIM, MAX_SEQ_LEN};
use dataset_loader::{Dataset, DatasetType};

use crate::{
    chat::generate_response,
    embeddings::Embeddings,
    llm::{LLM, LearningRateSchedule, TrainingConfig},
    output_projection::OutputProjection,
    serve_api::serve_api,
    startup_ui::{StartupChoice, select_startup_choice, select_training_data_choice},
    transformer::TransformerBlock,
    vocab::Vocab,
};

mod adam;
mod chat;
mod dataset_loader;
mod embeddings;
mod feed_forward;
mod layer_norm;
mod llm;
mod output_projection;
mod self_attention;
mod serve_api;
mod startup_ui;
mod transformer;
mod vocab;

enum RunMode {
    Startup,
    PreTrain(PathBuf),
    Load(PathBuf),
    ServeApi { port: u16, checkpoint: PathBuf },
}

fn parse_args(args: &[String]) -> Result<RunMode, String> {
    match args {
        [] => Ok(RunMode::Startup),
        [command, path] if command == "--pre-train" => {
            Ok(RunMode::PreTrain(PathBuf::from(path)))
        }
        [command, path] if command == "--load" => Ok(RunMode::Load(PathBuf::from(path))),
        [command, port, load_command, checkpoint]
            if command == "--serve-api" && load_command == "--load" =>
        {
            let port = port
                .parse::<u16>()
                .map_err(|_| format!("Invalid API port: {port}"))?;
            if port == 0 {
                return Err("API port must be between 1 and 65535".to_string());
            }
            Ok(RunMode::ServeApi {
                port,
                checkpoint: PathBuf::from(checkpoint),
            })
        }
        _ => Err(
            "Usage: cargo run [-- --pre-train <data-path> | --load <checkpoint-path> | --serve-api <port> --load <checkpoint-path>]"
                .to_string(),
        ),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_args(&args)?;
    let (training_data_path, checkpoint_to_load, api_port) = match mode {
        RunMode::Startup => {
            let Some(choice) = select_startup_choice()? else {
                return Ok(());
            };
            match choice {
                StartupChoice::Pretrain => {
                    let Some(path) = select_training_data_choice()? else {
                        return Ok(());
                    };
                    (Some(path), None, None)
                }
                StartupChoice::LoadModel(checkpoint) => (None, Some(checkpoint), None),
            }
        }
        RunMode::PreTrain(path) => (Some(path), None, None),
        RunMode::Load(checkpoint) => (None, Some(checkpoint), None),
        RunMode::ServeApi { port, checkpoint } => (None, Some(checkpoint), Some(port)),
    };
    let should_train = checkpoint_to_load.is_none();

    let model_path = if should_train {
        let training_path = training_data_path
            .as_deref()
            .ok_or("Training data is required for pre-training")?;
        let path = model_path_for_training(training_path)?;
        ensure_model_path_available(&path)?;
        Some(path)
    } else {
        None
    };

    let dataset = if let Some(path) = training_data_path.as_deref() {
        Some(Dataset::new(
            path.join("pretraining_data.json")
                .to_string_lossy()
                .to_string(),
            path.join("chat_training_data.json")
                .to_string_lossy()
                .to_string(),
            DatasetType::JSON,
        )?)
    } else {
        None
    };

    let mut llm = if let Some(checkpoint_path) = &checkpoint_to_load {
        let loaded = LLM::load_checkpoint(checkpoint_path).map_err(std::io::Error::other)?;
        println!("Loaded model from {}", checkpoint_path.display());
        loaded
    } else {
        let dataset = dataset
            .as_ref()
            .ok_or("Training data is required for pre-training")?;
        let mut vocab_set = std::collections::HashSet::new();
        Vocab::process_text_for_vocab(&dataset.pretraining_data, &mut vocab_set);
        Vocab::process_text_for_vocab(&dataset.chat_training_data, &mut vocab_set);

        let mut vocab_words: Vec<String> = vocab_set.into_iter().collect();
        vocab_words.sort();
        let vocab_words_refs: Vec<&str> = vocab_words.iter().map(|word| word.as_str()).collect();
        let vocab = Vocab::new(vocab_words_refs);

        let transformer_block_1 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
        let transformer_block_2 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
        let transformer_block_3 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
        let output_projection = OutputProjection::new(EMBEDDING_DIM, vocab.words.len());
        let embeddings = Embeddings::new(vocab.clone());
        LLM::new(
            vocab,
            vec![
                Box::new(embeddings),
                Box::new(transformer_block_1),
                Box::new(transformer_block_2),
                Box::new(transformer_block_3),
                Box::new(output_projection),
            ],
        )
    };

    println!("\n=== MODEL INFORMATION ===");
    let network_description = llm.network_description();
    println!("Network architecture: {network_description}");
    println!(
        "Model configuration -> max_seq_len: {MAX_SEQ_LEN}, embedding_dim: {EMBEDDING_DIM}, hidden_dim: {HIDDEN_DIM}"
    );
    let total_parameters = llm.total_parameters();
    println!("Total parameters: {total_parameters}");

    if should_train {
        let dataset = dataset
            .as_ref()
            .ok_or("Training data is required for pre-training")?;
        println!("\n=== PRE-TRAINING MODEL ===");
        let pretraining_count = dataset.pretraining_data.len();
        println!(
            "Pre-training on {pretraining_count} examples for 100 epochs with learning rate 0.0005"
        );

        let pretraining_examples: Vec<&str> = dataset
            .pretraining_data
            .iter()
            .map(|s| s.as_str())
            .collect();
        let chat_training_examples: Vec<&str> = dataset
            .chat_training_data
            .iter()
            .map(|s| s.as_str())
            .collect();

        let pretraining_config = TrainingConfig {
            epochs: 100,
            learning_rate: 0.0005,
            batch_size: 8,
            validation_fraction: 0.1,
            patience: 10,
            lr_schedule: LearningRateSchedule::CosineDecay,
            seed: 42,
            weight_decay: 0.0001,
            max_grad_norm: 5.0,
        };
        let _ = llm.train_with_config(pretraining_examples, &pretraining_config);

        println!("\n=== INSTRUCTION TUNING ===");
        let chat_training_count = dataset.chat_training_data.len();
        println!(
            "Instruction tuning on {chat_training_count} examples for 100 epochs with learning rate 0.0001"
        );

        let instruction_config = TrainingConfig {
            epochs: 100,
            learning_rate: 0.0001,
            batch_size: 8,
            validation_fraction: 0.1,
            patience: 10,
            lr_schedule: LearningRateSchedule::CosineDecay,
            seed: 84,
            weight_decay: 0.0001,
            max_grad_norm: 5.0,
        };
        let _ = llm.train_with_config(chat_training_examples, &instruction_config);

        let model_path = model_path
            .as_deref()
            .ok_or("Model destination is required for pre-training")?;
        save_new_checkpoint(&llm, model_path, &dataset.chat_training_data)?;
        println!("Saved trained model to {}", model_path.display());
    }

    let chat_examples = if let Some(dataset) = dataset {
        dataset.chat_training_data
    } else if let Some(checkpoint) = checkpoint_to_load.as_deref() {
        load_checkpoint_chat_examples(checkpoint)?
    } else {
        return Err("Chat data or a checkpoint is required".into());
    };

    if let Some(port) = api_port {
        serve_api(&mut llm, &chat_examples, port)?;
        return Ok(());
    }

    println!("\n=== INTERACTIVE CHAT ===");
    run_interactive_chat(
        &mut llm,
        &chat_examples,
        &mut std::io::stdin().lock(),
        &mut std::io::stdout().lock(),
    )?;

    Ok(())
}

fn run_interactive_chat<R: BufRead, W: Write>(
    llm: &mut LLM,
    chat_data: &[String],
    input: &mut R,
    output: &mut W,
) -> std::io::Result<()> {
    loop {
        write!(output, "\nEnter prompt: ")?;
        output.flush()?;

        let mut prompt = String::new();
        if input.read_line(&mut prompt)? == 0 {
            break;
        }

        let prompt = prompt.trim();
        if prompt.eq_ignore_ascii_case("exit") {
            writeln!(output, "Exiting interactive mode.")?;
            break;
        }
        if prompt.is_empty() {
            continue;
        }

        let result = generate_response(llm, chat_data, prompt);
        writeln!(output, "Model output: {result}")?;
    }

    Ok(())
}

fn model_path_for_training(training_path: &Path) -> std::io::Result<PathBuf> {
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

fn ensure_model_path_available(path: &Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("Model destination already exists: {}", path.display()),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn save_new_checkpoint(llm: &LLM, path: &Path, chat_data: &[String]) -> std::io::Result<()> {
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
    llm.save_checkpoint(path).map_err(std::io::Error::other)?;
    let json = serde_json::to_vec_pretty(chat_data).map_err(std::io::Error::other)?;
    std::fs::write(path.join("chat_training_data.json"), json)
}

fn load_checkpoint_chat_examples(checkpoint: &Path) -> std::io::Result<Vec<String>> {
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

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn interactive_chat_continues_until_exit() {
        let mut llm = LLM::default();
        let chat_data = vec!["User: hello Assistant: hi".to_string()];
        let mut input = Cursor::new("hello\nexit\n");
        let mut output = Vec::new();

        run_interactive_chat(&mut llm, &chat_data, &mut input, &mut output).unwrap();

        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("Model output: hi"));
        assert!(output.contains("Exiting interactive mode."));
    }

    #[test]
    fn parses_pretraining_command_with_data_path() {
        let args = vec!["--pre-train".to_string(), "data/set_1".to_string()];

        assert!(matches!(
            parse_args(&args),
            Ok(RunMode::PreTrain(path)) if path == std::path::Path::new("data/set_1")
        ));
    }

    #[test]
    fn parses_api_command_with_required_checkpoint() {
        let args = vec![
            "--serve-api".to_string(),
            "8080".to_string(),
            "--load".to_string(),
            "models/model_1".to_string(),
        ];

        assert!(matches!(
            parse_args(&args),
            Ok(RunMode::ServeApi { port: 8080, checkpoint })
                if checkpoint == std::path::Path::new("models/model_1")
        ));
    }

    #[test]
    fn rejects_api_command_without_checkpoint() {
        let args = vec!["--serve-api".to_string(), "8080".to_string()];

        assert!(parse_args(&args).is_err());
    }

    #[test]
    fn model_path_uses_training_folder_name() {
        assert_eq!(
            model_path_for_training(Path::new("data/training-data/data_1/")).unwrap(),
            PathBuf::from("models/model_data_1")
        );
        assert_eq!(
            model_path_for_training(Path::new("/tmp/custom-dataset")).unwrap(),
            PathBuf::from("models/model_custom-dataset")
        );
        assert_eq!(
            model_path_for_training(Path::new("data/training-data/data_2/.")).unwrap(),
            PathBuf::from("models/model_data_2")
        );
    }

    #[test]
    fn saving_new_checkpoint_does_not_overwrite_existing_directory() {
        let base = std::env::temp_dir().join(format!(
            "rustgpt-model-save-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = base.join("model_example.json");
        let llm = LLM::default();
        let chat_data = vec!["User: hello Assistant: hi </s>".to_string()];
        save_new_checkpoint(&llm, &path, &chat_data).unwrap();
        assert!(path.join("manifest.json").is_file());
        assert_eq!(load_checkpoint_chat_examples(&path).unwrap(), chat_data);
        let manifest = std::fs::read(path.join("manifest.json")).unwrap();
        assert_eq!(
            ensure_model_path_available(&path).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            save_new_checkpoint(&llm, &path, &[]).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(), manifest);
        std::fs::remove_dir_all(base).unwrap();
    }
}
