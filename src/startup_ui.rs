//! Ratatui screens for choosing how RustGPT starts and how a new model is saved.
//!
//! The startup screen shows model information and offers training or loading a
//! saved checkpoint. The training-data screen chooses a folder containing raw
//! pre-training text and instruction/chat examples. The save-format screen
//! chooses readable multi-file JSON or compact binary output. Esc/Ctrl+C
//! cancels a screen, while `q` selects its documented default.

use std::path::{Path, PathBuf};

use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph},
};

use crate::{EMBEDDING_DIM, HIDDEN_DIM, MAX_SEQ_LEN};

/// The user's selection from the first screen of the startup TUI.
pub enum StartupChoice {
    /// Continue to training-data and checkpoint-format selection.
    Pretrain,
    /// Load this previously saved model checkpoint.
    LoadModel(PathBuf),
}

/// Returns checkpoint paths discovered in the standard models directory.
fn available_model_paths() -> Vec<PathBuf> {
    model_paths_in(Path::new("models"))
}

/// Finds named and legacy checkpoints in a directory and orders them for display.
fn model_paths_in(directory: &Path) -> Vec<PathBuf> {
    let mut models = std::fs::read_dir(directory)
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
            let name = path.file_name()?;
            if path.is_dir() && name.as_encoded_bytes().starts_with(b"model_") {
                return Some((true, 0, path));
            }
            let name = name.to_str()?;
            let timestamp_text = if path.is_dir() {
                name.rsplit_once('_')?.1
            } else {
                name.rsplit_once('_')?.1.strip_suffix(".json")?
            };
            timestamp_text
                .parse::<u128>()
                .ok()
                .map(|timestamp| (false, timestamp, path))
        })
        .collect::<Vec<(bool, u128, PathBuf)>>();

    models.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    models.into_iter().map(|(_, _, path)| path).collect()
}

/// Lists datasets containing both raw-text and chat-training JSON files.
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

/// Identifies keys that cancel the current TUI screen.
fn is_exit_key(key: KeyEvent) -> bool {
    key.code == KeyCode::Esc
        || (key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C')))
}

/// Displays the startup screen and returns whether to train or load a checkpoint.
///
/// This first screen presents model settings and command-line examples. Choosing
/// pre-training leads to the dataset picker and then the format picker; choosing
/// a saved model skips training and opens chat after it is loaded.
pub fn select_startup_choice() -> std::io::Result<Option<StartupChoice>> {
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
                    Constraint::Length(8),
                ])
                .split(area);

            let info = format!(
                "RustGPT - Transformer Language Model from Scratch\n\nArchitecture: Embeddings + 3 Transformer blocks + Output Projection\nAttention: 4 heads  |  Embedding: {EMBEDDING_DIM}  |  Hidden: {HIDDEN_DIM}  |  Context: {MAX_SEQ_LEN}\nTraining: Adam  |  Pre-training + Instruction tuning  |  JSON / binary checkpoints"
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

            let commands = Paragraph::new(
                "↑/↓, j/k: Navigate  |  Enter: Select\nEsc/Ctrl+C: Exit  |  q: Default choice\ncargo run\ncargo run -- --pre-train <data-path> [--save-format <json|bin>]\ncargo run -- --load <checkpoint-path>\ncargo run -- --serve-api <port> --load <checkpoint-path>",
            )
            .block(
                Block::default()
                    .title(" Keyboard and CLI Commands ")
                    .borders(Borders::ALL),
            )
            .style(Style::default().fg(Color::Yellow));
            frame.render_widget(commands, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if is_exit_key(key) {
                break None;
            }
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
                    break Some(if selected == 0 {
                        StartupChoice::Pretrain
                    } else {
                        StartupChoice::LoadModel(models[selected - 1].clone())
                    });
                }
                KeyCode::Char('q') => break Some(StartupChoice::Pretrain),
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(choice)
}

/// Displays available datasets and returns the selected training-data folder.
///
/// Each dataset is expected to contain `pretraining_data.json` for learning
/// general next-token patterns and `chat_training_data.json` for instruction
/// tuning. `None` means the user cancelled rather than selecting a folder.
pub fn select_training_data_choice() -> std::io::Result<Option<PathBuf>> {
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

            let footer = Paragraph::new("↑/↓ or j/k: Move  |  Enter: Select  |  Esc: Exit")
                .block(Block::default().title(" Controls ").borders(Borders::ALL))
                .style(Style::default().fg(Color::Yellow));
            frame.render_widget(footer, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if is_exit_key(key) {
                break None;
            }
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
                    break Some(folders[selected].clone());
                }
                KeyCode::Char('q') => break Some(folders[0].clone()),
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(selected_path)
}

/// The on-disk representation used for a newly trained checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveFormat {
    /// Store the model across readable JSON files and chat examples separately.
    Json,
    /// Store the model and chat examples together in one compact binary file.
    Bin,
}

/// The display labels and corresponding save formats shown by the format picker.
const SAVE_FORMAT_OPTIONS: [(SaveFormat, &str); 2] = [
    (
        SaveFormat::Json,
        "JSON  - multiple human-readable files (default)",
    ),
    (SaveFormat::Bin, "Binary - single compact model.bin file"),
];

/// Displays the checkpoint-format screen and returns JSON or binary selection.
///
/// JSON is the default because its files are easier for beginners to inspect;
/// binary is a compact alternative. The picker only appears when starting a
/// new training run, before the model is trained and saved.
pub fn select_save_format_choice() -> std::io::Result<Option<SaveFormat>> {
    let mut list_state = ListState::default();
    list_state.select(Some(0));

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let choice = loop {
        terminal.draw(|frame| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(6),
                    Constraint::Min(6),
                    Constraint::Length(3),
                ])
                .split(frame.area());

            let info = Paragraph::new(
                "Checkpoint Format Selection\n\nChoose how the trained model is saved to models/model_<training-folder>.\nBoth formats can be loaded later from the startup screen.",
            )
            .block(Block::default().title(" Save Format ").borders(Borders::ALL));
            frame.render_widget(info, chunks[0]);

            let items = SAVE_FORMAT_OPTIONS
                .iter()
                .map(|(_, label)| ListItem::new(format!("○  {label}")))
                .collect::<Vec<ListItem>>();
            let list = List::new(items)
                .block(Block::default().title(" Select Format ").borders(Borders::ALL))
                .highlight_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
                .highlight_symbol("● ");
            frame.render_stateful_widget(list, chunks[1], &mut list_state);

            let footer = Paragraph::new(
                "↑/↓ or j/k: Move  |  Enter: Start training  |  q: JSON  |  Esc: Exit",
            )
            .block(Block::default().title(" Controls ").borders(Borders::ALL))
            .style(Style::default().fg(Color::Yellow));
            frame.render_widget(footer, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if is_exit_key(key) {
                break None;
            }
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => {
                    let selected = list_state.selected().unwrap_or(0);
                    list_state.select(Some(selected.saturating_sub(1)));
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let selected = list_state.selected().unwrap_or(0);
                    list_state.select(Some((selected + 1).min(SAVE_FORMAT_OPTIONS.len() - 1)));
                }
                KeyCode::Enter => {
                    let selected = list_state.selected().unwrap_or(0);
                    break Some(SAVE_FORMAT_OPTIONS[selected].0);
                }
                KeyCode::Char('q') => break Some(SaveFormat::Json),
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(choice)
}

/// What to do with a model that was just loaded from a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadAction {
    /// Talk to the model in the terminal.
    Chat,
    /// Expose the model through the JWT-protected HTTP API.
    ServeApi,
}

/// Port used by the API when the user leaves the port field empty.
pub const DEFAULT_API_PORT: u16 = 5656;

const LOAD_ACTION_OPTIONS: [(LoadAction, &str); 2] = [
    (
        LoadAction::Chat,
        "Chat - talk to the model in this terminal (default)",
    ),
    (
        LoadAction::ServeApi,
        "Serve API - start the HTTP API with a JWT api-key",
    ),
];

/// Turns the text typed on the port screen into a port number.
///
/// Empty input means "use the default"; otherwise the text must be 1-65535.
pub fn parse_port_input(input: &str) -> Result<u16, String> {
    let input = input.trim();
    if input.is_empty() {
        return Ok(DEFAULT_API_PORT);
    }
    match input.parse::<u16>() {
        Ok(0) | Err(_) => Err("Port must be a number between 1 and 65535".to_string()),
        Ok(port) => Ok(port),
    }
}

/// Shows a screen asking whether the loaded model should chat or serve the API.
///
/// Returns `None` when the user cancels with Esc/Ctrl+C; `q` selects chat.
pub fn select_load_action() -> std::io::Result<Option<LoadAction>> {
    let mut list_state = ListState::default();
    list_state.select(Some(0));

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;

    let choice = loop {
        terminal.draw(|frame| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(6),
                    Constraint::Min(6),
                    Constraint::Length(3),
                ])
                .split(frame.area());

            let info = Paragraph::new(
                "Model Loaded Action\n\nChoose how to use the loaded model.\nServing the API prints a JWT api-key that every request must send.",
            )
            .block(Block::default().title(" Load Model ").borders(Borders::ALL));
            frame.render_widget(info, chunks[0]);

            let items = LOAD_ACTION_OPTIONS
                .iter()
                .map(|(_, label)| ListItem::new(format!("○  {label}")))
                .collect::<Vec<ListItem>>();
            let list = List::new(items)
                .block(Block::default().title(" Select Action ").borders(Borders::ALL))
                .highlight_style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD))
                .highlight_symbol("● ");
            frame.render_stateful_widget(list, chunks[1], &mut list_state);

            let footer = Paragraph::new(
                "↑/↓ or j/k: Move  |  Enter: Select  |  q: Chat  |  Esc: Exit",
            )
            .block(Block::default().title(" Controls ").borders(Borders::ALL))
            .style(Style::default().fg(Color::Yellow));
            frame.render_widget(footer, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if is_exit_key(key) {
                break None;
            }
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => {
                    let selected = list_state.selected().unwrap_or(0);
                    list_state.select(Some(selected.saturating_sub(1)));
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let selected = list_state.selected().unwrap_or(0);
                    list_state.select(Some((selected + 1).min(LOAD_ACTION_OPTIONS.len() - 1)));
                }
                KeyCode::Enter => {
                    let selected = list_state.selected().unwrap_or(0);
                    break Some(LOAD_ACTION_OPTIONS[selected].0);
                }
                KeyCode::Char('q') => break Some(LoadAction::Chat),
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(choice)
}

/// Shows a text-input screen for the API port.
///
/// Only digits are accepted; Enter with an empty field uses
/// [`DEFAULT_API_PORT`]. Invalid ports show an error and keep the screen open.
/// Returns `None` when the user cancels with Esc/Ctrl+C.
pub fn select_api_port() -> std::io::Result<Option<u16>> {
    let mut input = String::new();
    let mut error: Option<String> = None;

    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;

    let port = loop {
        terminal.draw(|frame| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(5),
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Min(0),
                ])
                .split(frame.area());

            let info = Paragraph::new(format!(
                "API Port\n\nType a port (1-65535) or press Enter to use the default {DEFAULT_API_PORT}."
            ))
            .block(Block::default().title(" Serve API ").borders(Borders::ALL));
            frame.render_widget(info, chunks[0]);

            let field = Paragraph::new(format!("{input}█"))
                .block(Block::default().title(" Port ").borders(Borders::ALL))
                .style(Style::default().fg(Color::Cyan));
            frame.render_widget(field, chunks[1]);

            let message = error
                .clone()
                .unwrap_or_else(|| "Enter: Start API  |  Backspace: Delete  |  Esc: Exit".to_string());
            let color = if error.is_some() { Color::Red } else { Color::Yellow };
            let footer = Paragraph::new(message)
                .block(Block::default().title(" Controls ").borders(Borders::ALL))
                .style(Style::default().fg(color));
            frame.render_widget(footer, chunks[2]);
        })?;

        if event::poll(std::time::Duration::from_millis(100))?
            && let Event::Key(key) = event::read()?
        {
            if is_exit_key(key) {
                break None;
            }
            match key.code {
                KeyCode::Char(c) if c.is_ascii_digit() && input.len() < 5 => {
                    input.push(c);
                    error = None;
                }
                KeyCode::Backspace => {
                    input.pop();
                    error = None;
                }
                KeyCode::Enter => match parse_port_input(&input) {
                    Ok(port) => break Some(port),
                    Err(message) => error = Some(message),
                },
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies JSON is first and therefore the default format choice.
    #[test]
    fn save_format_options_default_to_json() {
        assert_eq!(SAVE_FORMAT_OPTIONS[0].0, SaveFormat::Json);
        assert_eq!(SAVE_FORMAT_OPTIONS[1].0, SaveFormat::Bin);
    }

    /// Verifies Escape and Ctrl+C cancel while plain `c` does not.
    #[test]
    fn port_input_defaults_and_validates() {
        assert_eq!(parse_port_input(""), Ok(5656));
        assert_eq!(parse_port_input(" 8080 "), Ok(8080));
        assert!(parse_port_input("0").is_err());
        assert!(parse_port_input("70000").is_err());
    }

    #[test]
    fn load_action_defaults_to_chat() {
        assert_eq!(LOAD_ACTION_OPTIONS[0].0, LoadAction::Chat);
    }

    #[test]
    fn startup_exit_keys_include_escape_and_ctrl_c() {
        assert!(is_exit_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)));
        assert!(is_exit_key(KeyEvent::new(
            KeyCode::Char('c'),
            KeyModifiers::CONTROL
        )));
        assert!(!is_exit_key(KeyEvent::new(
            KeyCode::Char('c'),
            KeyModifiers::NONE
        )));
    }

    /// Verifies named model folders and legacy timestamped checkpoints are listed.
    #[test]
    fn model_selection_lists_named_and_legacy_checkpoints() {
        let base = std::env::temp_dir().join(format!(
            "rustgpt-model-list-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(base.join("model_custom-dataset")).unwrap();
        std::fs::create_dir(base.join("model_data_1")).unwrap();
        std::fs::create_dir(base.join("llm_model_10")).unwrap();
        std::fs::write(base.join("llm_model_9.json"), "{}").unwrap();

        assert_eq!(
            model_paths_in(&base),
            vec![
                base.join("model_data_1"),
                base.join("model_custom-dataset"),
                base.join("llm_model_10"),
                base.join("llm_model_9.json"),
            ]
        );
        std::fs::remove_dir_all(base).unwrap();
    }
}
