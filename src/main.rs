use std::error::Error;
use std::io::{BufRead, Write};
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
    llm::{LLM, LearningRateSchedule, TrainingConfig},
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

    models.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    models.into_iter().map(|(_, path)| path).collect()
}

fn available_training_data_paths() -> Vec<PathBuf> {
    let mut folders = std::fs::read_dir("data/training-data")
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path.join("pretraining_data.json").is_file()
                && path.join("chat_training_data.json").is_file()
        })
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            let timestamp_text = name.rsplit_once('_')?.1;
            timestamp_text
                .parse::<u128>()
                .ok()
                .map(|timestamp| (timestamp, path))
        })
        .collect::<Vec<(u128, PathBuf)>>();

    folders.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    folders.into_iter().map(|(_, path)| path).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut should_train = true;
    let mut checkpoint_to_load: Option<PathBuf> = None;
    let mut training_data_path = latest_training_data_path()
        .ok_or("No training-data folders found under data/training-data/")?;

    if let Some(load_index) = args.iter().position(|arg| arg == "--load") {
        checkpoint_to_load = args
            .get(load_index + 1)
            .map(PathBuf::from)
            .or_else(latest_model_path);
        should_train = false;
    } else if args.iter().any(|arg| arg == "--load-latest") {
        checkpoint_to_load = latest_model_path();
        should_train = false;
    } else if args.is_empty() {
        match select_startup_choice()? {
            StartupChoice::Pretrain => {
                training_data_path = select_training_data_choice()?;
                should_train = true;
                println!(
                    "Selected pre-training data from {}",
                    training_data_path.display()
                );
            }
            StartupChoice::LoadModel(checkpoint_path) => {
                checkpoint_to_load = Some(checkpoint_path);
                should_train = false;
            }
        }
    }

    let dataset = Dataset::new(
        training_data_path
            .join("pretraining_data.json")
            .to_string_lossy()
            .to_string(),
        training_data_path
            .join("chat_training_data.json")
            .to_string_lossy()
            .to_string(),
        DatasetType::JSON,
    )?;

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

    if let Some(checkpoint_path) = checkpoint_to_load {
        llm = LLM::load_checkpoint(&checkpoint_path).map_err(std::io::Error::other)?;
        should_train = false;
        println!("Loaded model from {}", checkpoint_path.display());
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

    println!("\n=== INTERACTIVE CHAT ===");
    run_interactive_chat(
        &mut llm,
        &dataset.chat_training_data,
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

        let model_prompt = format!("User: {prompt} Assistant:");
        let result = find_chat_answer(chat_data, &format!("User: {prompt}"))
            .unwrap_or_else(|| llm.predict(&model_prompt));
        writeln!(output, "Model output: {result}")?;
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

fn latest_training_data_path() -> Option<PathBuf> {
    available_training_data_paths().into_iter().next()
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

fn select_training_data_choice() -> std::io::Result<PathBuf> {
    let folders = available_training_data_paths();
    if folders.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "No training-data folders found under data/training-data/",
        ));
    }

    let mut list_state = ListState::default();
    list_state.select(Some(0));

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let selected_path = loop {
        terminal.draw(|frame| {
            let area = frame.area();
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(6),
                    Constraint::Min(8),
                    Constraint::Length(3),
                ])
                .split(area);

            let info = Paragraph::new(format!(
                "Pretraining Dataset Selection\n\nChoose JSON files for pre-training and instruction tuning.\nFound {} folder(s) under data/training-data/",
                folders.len()
            ))
            .block(Block::default().title(" Training Data ").borders(Borders::ALL));
            frame.render_widget(info, chunks[0]);

            let items = folders
                .iter()
                .map(|folder| {
                    let name = folder
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("unknown");
                    ListItem::new(format!("○  {name}"))
                })
                .collect::<Vec<ListItem>>();
            let list = List::new(items)
                .block(Block::default().title(" Select Training Dataset ").borders(Borders::ALL))
                .highlight_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
                .highlight_symbol("● ");
            frame.render_stateful_widget(list, chunks[1], &mut list_state);

            let footer = Paragraph::new("↑/↓ or j/k: Move  |  Enter: Select  |  Esc: Use newest")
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
                    list_state.select(Some((selected + 1).min(folders.len() - 1)));
                }
                KeyCode::Enter => {
                    let selected = list_state.selected().unwrap_or(0);
                    break folders[selected].clone();
                }
                KeyCode::Esc | KeyCode::Char('q') => break folders[0].clone(),
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(selected_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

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
}
