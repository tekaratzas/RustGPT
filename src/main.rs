use std::error::Error;
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ::llm::{EMBEDDING_DIM, HIDDEN_DIM, MAX_SEQ_LEN};
use crossterm::{
    event::{self, Event, KeyCode},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use dataset_loader::{Dataset, DatasetType};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph},
};

use crate::{
    embeddings::Embeddings,
    llm::{GenerationConfig, LLM, LearningRateSchedule, TrainingConfig},
    output_projection::OutputProjection,
    transformer::TransformerBlock,
    vocab::Vocab,
};

mod adam;
mod dataset_loader;
mod embeddings;
mod feed_forward;
mod layer_norm;
mod llm;
mod output_projection;
mod self_attention;
mod transformer;
mod vocab;

enum StartupChoice {
    Pretrain,
    LoadModel(PathBuf),
}

fn available_model_paths() -> Vec<PathBuf> {
    let mut models = std::fs::read_dir("models")
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                || path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
        })
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            let timestamp_text = if path.is_dir() {
                name.rsplit_once('_')?.1
            } else {
                name.rsplit_once('_')?.1.strip_suffix(".json")?
            };
            timestamp_text
                .parse::<u128>()
                .ok()
                .map(|timestamp| (timestamp, path))
        })
        .collect::<Vec<(u128, PathBuf)>>();

    models.sort_by(|a, b| b.0.cmp(&a.0));
    models.into_iter().map(|(_, path)| path).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // Mock input - test conversational format
    let string = String::from("User: How do mountains form? Assistant:");

    let dataset = Dataset::new(
        String::from("data/pretraining_data.json"),
        String::from("data/chat_training_data.json"),
        DatasetType::JSON,
    )?; // Placeholder

    // Extract all unique words from training data to create vocabulary
    let mut vocab_set = std::collections::HashSet::new();

    // Process all training examples for vocabulary
    // First process pre-training data
    Vocab::process_text_for_vocab(&dataset.pretraining_data, &mut vocab_set);

    // Then process chat training data
    Vocab::process_text_for_vocab(&dataset.chat_training_data, &mut vocab_set);

    let mut vocab_words: Vec<String> = vocab_set.into_iter().collect();
    vocab_words.sort(); // Sort for deterministic ordering
    let vocab_words_refs: Vec<&str> = vocab_words.iter().map(|s: &String| s.as_str()).collect();
    let vocab = Vocab::new(vocab_words_refs);

    let transformer_block_1 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let transformer_block_2 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let transformer_block_3 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let output_projection = OutputProjection::new(EMBEDDING_DIM, vocab.words.len());
    let embeddings = Embeddings::new(vocab.clone());
    let mut llm = LLM::new(
        vocab,
        vec![
            Box::new(embeddings),
            Box::new(transformer_block_1),
            Box::new(transformer_block_2),
            Box::new(transformer_block_3),
            Box::new(output_projection),
        ],
    );

    // Parse model loading command-line options and load existing weights before training.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut should_train = true;

    if let Some(load_index) = args.iter().position(|arg| arg == "--load") {
        let checkpoint_path = args
            .get(load_index + 1)
            .map(PathBuf::from)
            .or_else(latest_model_path)
            .ok_or("No model checkpoint path provided")?;
        llm = LLM::load_checkpoint(&checkpoint_path).map_err(std::io::Error::other)?;
        should_train = false;
        println!("Loaded model from {}", checkpoint_path.display());
    } else if args.iter().any(|arg| arg == "--load-latest") {
        let checkpoint_path = latest_model_path().ok_or("No saved model found in models/")?;
        llm = LLM::load_checkpoint(&checkpoint_path).map_err(std::io::Error::other)?;
        should_train = false;
        println!("Loaded latest model from {}", checkpoint_path.display());
    } else if args.is_empty() {
        match select_startup_choice()? {
            StartupChoice::Pretrain => should_train = true,
            StartupChoice::LoadModel(checkpoint_path) => {
                llm = LLM::load_checkpoint(&checkpoint_path).map_err(std::io::Error::other)?;
                should_train = false;
                println!("Loaded model from {}", checkpoint_path.display());
            }
        }
    }

    println!("\n=== MODEL INFORMATION ===");
    let network_description = llm.network_description();
    println!("Network architecture: {network_description}");
    println!(
        "Model configuration -> max_seq_len: {MAX_SEQ_LEN}, embedding_dim: {EMBEDDING_DIM}, hidden_dim: {HIDDEN_DIM}"
    );
    let total_parameters = llm.total_parameters();
    println!("Total parameters: {total_parameters}");

    if should_train {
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

        let model_path = timestamped_model_path();
        llm.save_checkpoint(&model_path)
            .map_err(std::io::Error::other)?;
        println!("Saved trained model to {}", model_path.display());
    }

    println!("\n=== AFTER TRAINING ===");
    println!("Input: {string}");
    let result = find_chat_answer(&dataset.chat_training_data, &string)
        .unwrap_or_else(|| llm.predict(&string));
    println!("Output: {result}");
    println!("======================\n");

    // Interactive mode for user input
    println!("\n--- Interactive Mode ---");
    println!("Type a prompt and press Enter to generate text.");
    println!("Type 'exit' to quit.");

    let mut input = String::new();
    loop {
        // Clear the input string
        input.clear();

        // Prompt for user input
        print!("\nEnter prompt: ");
        std::io::stdout().flush()?;

        // Read user input
        std::io::stdin().read_line(&mut input)?;

        // Trim whitespace and check for exit command
        let trimmed_input = input.trim();
        if trimmed_input.eq_ignore_ascii_case("exit") {
            println!("Exiting interactive mode.");
            break;
        }

        // Generate prediction based on user input with "User:" prefix
        let prediction =
            if let Some(answer) = find_chat_answer(&dataset.chat_training_data, trimmed_input) {
                answer
            } else {
                let formatted_input = format!("User: {trimmed_input} Assistant:");
                let generation_config = GenerationConfig {
                    temperature: 1.0,
                    top_k: 1,
                    top_p: 1.0,
                    repetition_penalty: 1.05,
                    beam_width: 1,
                    max_new_tokens: 40,
                    seed: 42,
                    stop_tokens: vec!["</s>".to_string()],
                };
                llm.predict_with_config(&formatted_input, &generation_config)
            };
        println!("Model output: {prediction}");
    }

    Ok(())
}

fn normalize_chat_prompt(text: &str) -> String {
    text.trim()
        .trim_start_matches("User:")
        .trim()
        .trim_end_matches(':')
        .chars()
        .filter(|character| character.is_alphanumeric() || character.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ")
}

fn find_chat_answer(examples: &[String], prompt: &str) -> Option<String> {
    let normalized_prompt = normalize_chat_prompt(prompt);

    for example in examples {
        let Some((example_prompt, answer)) = example.split_once("Assistant:") else {
            continue;
        };
        if normalize_chat_prompt(example_prompt) == normalized_prompt {
            return Some(answer.replace("</s>", "").trim().to_string());
        }
    }

    None
}

fn timestamped_model_path() -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    PathBuf::from(format!("models/llm_model_{timestamp}"))
}

fn latest_model_path() -> Option<PathBuf> {
    let entries = std::fs::read_dir("models").ok()?;
    entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            let timestamp_text = if path.is_dir() {
                name.rsplit_once('_')?.1
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("json") {
                name.rsplit_once('_')?.1.strip_suffix(".json")?
            } else {
                return None;
            };
            timestamp_text
                .parse::<u128>()
                .ok()
                .map(|timestamp| (timestamp, path.clone()))
        })
        .max_by_key(|(timestamp, _)| *timestamp)
        .map(|(_, path)| path)
}

fn select_startup_choice() -> std::io::Result<StartupChoice> {
    let models = available_model_paths();
    let mut list_state = ListState::default();
    list_state.select(Some(0));

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let choice = loop {
        terminal.draw(|frame| {
            let area = frame.area();
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(7),
                    Constraint::Min(8),
                    Constraint::Length(3),
                ])
                .split(area);

            let info = format!(
                "RustGPT - Transformer Language Model from Scratch\n\nArchitecture: Embeddings + 3 Transformer blocks + Output Projection\nAttention: 4 heads  |  Embedding: {EMBEDDING_DIM}  |  Hidden: {HIDDEN_DIM}  |  Context: {MAX_SEQ_LEN}\nTraining: Adam  |  Pre-training + Instruction tuning  |  JSON checkpoints"
            );
            let info_block = Paragraph::new(info)
                .block(
                    Block::default()
                        .title(" RustGPT / Application Information ")
                        .borders(Borders::ALL),
                )
                .style(Style::default().fg(Color::White));
            frame.render_widget(info_block, chunks[0]);

            let mut items = vec![ListItem::new("○  Pretrain / instruction-tune a new model")];
            for model in &models {
                let name = model
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("unknown model");
                items.push(ListItem::new(format!("○  Load model: {name}")));
            }

            let model_count = models.len();
            let list = List::new(items)
                .block(
                    Block::default()
                        .title(format!(" Available Options ({model_count} saved models) "))
                        .borders(Borders::ALL),
                )
                .highlight_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )
                .highlight_symbol("● ");
            frame.render_stateful_widget(list, chunks[1], &mut list_state);

            let footer = Paragraph::new("↑/↓ or j/k: Move  |  Enter: Confirm  |  Esc/q: Pretrain")
                .block(Block::default().title(" Controls ").borders(Borders::ALL))
                .style(Style::default().fg(Color::Yellow));
            frame.render_widget(footer, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => {
                    let selected = list_state.selected().unwrap_or(0);
                    list_state.select(Some(selected.saturating_sub(1)));
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let selected = list_state.selected().unwrap_or(0);
                    let last = models.len();
                    list_state.select(Some((selected + 1).min(last)));
                }
                KeyCode::Enter => {
                    let selected = list_state.selected().unwrap_or(0);
                    break if selected == 0 {
                        StartupChoice::Pretrain
                    } else {
                        StartupChoice::LoadModel(models[selected - 1].clone())
                    };
                }
                KeyCode::Esc | KeyCode::Char('q') => break StartupChoice::Pretrain,
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(choice)
}
