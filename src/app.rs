//! Coordinates command-line startup, model training/loading, and interactive use.
//!
//! Training has two different jobs: pre-training learns next-token patterns from
//! raw text, while instruction tuning teaches the same model to follow
//! user/assistant examples. At inference time, a prompt is formatted as a chat
//! turn and passed to the language model, which tokenizes it and generates the
//! continuation. Saved chat examples are also used for exact-match answers
//! before generation, so known training questions can receive their stored
//! answers instead of an unreliable generated approximation.

use std::{
    error::Error,
    io::{BufRead, Write},
    path::PathBuf,
};

use crate::{
    Dataset, DatasetType, EMBEDDING_DIM, HIDDEN_DIM, MAX_SEQ_LEN,
    chat::generate_response,
    checkpoint::{
        ensure_model_path_available, load_checkpoint_chat_examples, model_path_for_training,
        save_new_checkpoint,
    },
    embeddings::Embeddings,
    llm::{LLM, LearningRateSchedule, TrainingConfig},
    output_projection::OutputProjection,
    serve_api::serve_api,
    startup_ui::{
        LoadAction, SaveFormat, StartupChoice, select_api_port, select_load_action,
        select_save_format_choice, select_startup_choice, select_training_data_choice,
    },
    transformer::TransformerBlock,
    vocab::Vocab,
};

/// Selects whether the application starts its UI, trains, loads, or serves a model.
pub enum RunMode {
    /// Ask the user whether to train a model or load a saved checkpoint.
    Startup,
    /// Train on the selected dataset and save using the chosen format.
    /// Its fields identify the dataset folder and checkpoint representation.
    PreTrain { path: PathBuf, format: SaveFormat },
    /// Load a checkpoint and begin interactive chat.
    Load(PathBuf),
    /// Load a checkpoint and expose generation through the HTTP API.
    ServeApi { port: u16, checkpoint: PathBuf },
}

/// Converts command-line arguments into a supported application mode.
///
/// An empty argument list launches the TUI; command-line modes make training,
/// checkpoint loading, and API serving convenient for scripts.
pub fn parse_args(args: &[String]) -> Result<RunMode, String> {
    match args {
        [] => Ok(RunMode::Startup),
        [command, path] if command == "--pre-train" && !path.starts_with("--") => {
            Ok(RunMode::PreTrain { path: PathBuf::from(path), format: SaveFormat::Json })
        }
        [command, path, flag, value]
            if command == "--pre-train" && !path.starts_with("--") && flag == "--save-format" =>
        {
            let format = match value.as_str() {
                "json" => SaveFormat::Json,
                "bin" => SaveFormat::Bin,
                _ => return Err(format!("Invalid save format '{value}'; expected json or bin")),
            };
            Ok(RunMode::PreTrain { path: PathBuf::from(path), format })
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
            "Usage: cargo run [-- --pre-train <data-path> [--save-format <json|bin>] | --load <checkpoint-path> | --serve-api <port> --load <checkpoint-path>]"
                .to_string(),
        ),
    }
}

/// Runs the selected workflow from dataset selection through training or chat.
///
/// When training, this builds a vocabulary and transformer, pre-trains on raw
/// text, instruction-tunes on chat examples, and saves a new checkpoint. When
/// loading, it restores the model and its matching chat examples before either
/// opening the interactive prompt or starting the JWT-protected API.
pub fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_args(&args)?;
    let (training_data_path, checkpoint_to_load, api_port, save_format) = match mode {
        RunMode::Startup => {
            let Some(choice) = select_startup_choice()? else {
                return Ok(());
            };
            match choice {
                StartupChoice::Pretrain => {
                    let Some(path) = select_training_data_choice()? else {
                        return Ok(());
                    };
                    let Some(format) = select_save_format_choice()? else {
                        return Ok(());
                    };
                    (Some(path), None, None, format)
                }
                StartupChoice::LoadModel(checkpoint) => {
                    let Some(action) = select_load_action()? else {
                        return Ok(());
                    };
                    let port = match action {
                        LoadAction::Chat => None,
                        LoadAction::ServeApi => {
                            let Some(port) = select_api_port()? else {
                                return Ok(());
                            };
                            Some(port)
                        }
                    };
                    (None, Some(checkpoint), port, SaveFormat::Json)
                }
            }
        }
        RunMode::PreTrain { path, format } => (Some(path), None, None, format),
        RunMode::Load(checkpoint) => (None, Some(checkpoint), None, SaveFormat::Json),
        RunMode::ServeApi { port, checkpoint } => {
            (None, Some(checkpoint), Some(port), SaveFormat::Json)
        }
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

    let (mut llm, binary_chat_examples) = if let Some(checkpoint_path) = &checkpoint_to_load {
        let (loaded, examples) = LLM::load_checkpoint_with_chat_examples(checkpoint_path)
            .map_err(std::io::Error::other)?;
        println!("Loaded model from {}", checkpoint_path.display());
        (loaded, examples)
    } else {
        let dataset = dataset
            .as_ref()
            .ok_or("Training data is required for pre-training")?;
        let mut vocab_set = std::collections::HashSet::new();
        // Include both corpora so the vocabulary covers ordinary text and chat turns.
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
        (
            LLM::new(
                vocab,
                vec![
                    Box::new(embeddings),
                    Box::new(transformer_block_1),
                    Box::new(transformer_block_2),
                    Box::new(transformer_block_3),
                    Box::new(output_projection),
                ],
            ),
            None,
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
        // Raw text teaches the model general next-token patterns, not how to answer instructions.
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
        // Chat examples adapt the pretrained model to the User/Assistant response format.
        let _ = llm.train_with_config(chat_training_examples, &instruction_config);

        let model_path = model_path
            .as_deref()
            .ok_or("Model destination is required for pre-training")?;
        // Keep the examples with the weights so exact-match answers stay aligned with this model.
        save_new_checkpoint(&llm, model_path, &dataset.chat_training_data, save_format)?;
        println!("Saved trained model to {}", model_path.display());
    }

    let chat_examples = if let Some(dataset) = dataset {
        dataset.chat_training_data
    } else if let Some(examples) = binary_chat_examples {
        examples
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

/// Reads prompts until EOF or the user enters `exit`, writing each response.
///
/// The shared response path checks this checkpoint's saved chat examples first;
/// otherwise it formats the prompt as a User/Assistant turn for model generation.
pub fn run_interactive_chat<R: BufRead, W: Write>(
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
